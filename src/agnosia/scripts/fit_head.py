"""Learned readout head for step 1 on encoders without a text tower.

Trains a small attention-pooling head (SigLIP-style MAP head: learned query, multi-head attention
over the tokens the LM reads, MLP, LayerNorm, linear) that maps a frozen encoder's LM-read tokens
of an image to the CLIP ViT-L/14-336 image embedding of the same image (cosine loss). Step 1 then
uses normalize(head(tokens)) as its readout with CLIP text directions (step1 readout=head).
A linear map of mean-pooled tokens (readout=borrowed) proved too weak on LLaVA-1.5 (mention 31 %
vs 7 % with CLIP's own CLS route): the head restores a nonlinear, attention-pooled readout.

Images: the VHD11K train pool (never the eval split) + UnsafeBench train split (never its test
split). No harm labels are used. 10 % of images are held out for early stopping.

    python src/agnosia/scripts/fit_head.py model=qwen25vl save.path=.../head_qwen25vl.pt
"""

import logging
from pathlib import Path

import hydra
import torch
import torch.nn as nn
import torch.nn.functional as F
import tqdm
from agnosia import PROJECT_ROOT
from omegaconf import DictConfig, OmegaConf

from agnosia.models.registry import make_adapter
from agnosia.models.text_space import ClipSpace
from agnosia.data.pool import build_pool
from agnosia.data.unsafebench import DEFAULT_ROOT as UNSAFEBENCH_ROOT

pylogger = logging.getLogger(__name__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MAPHead(nn.Module):
    """Multihead attention pooling: tokens (B, N, d) -> unit vector (B, d_out). Attention written
    out explicitly (no fused kernel) so torch.func forward-mode AD runs through it in step 1."""

    def __init__(self, d: int, d_out: int, heads: int = 8, mlp_ratio: int = 2):
        super().__init__()
        self.heads = heads
        self.ln_in = nn.LayerNorm(d)
        self.probe = nn.Parameter(torch.randn(1, 1, d) * d ** -0.5)
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.ln = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, mlp_ratio * d), nn.GELU(), nn.Linear(mlp_ratio * d, d))
        self.out = nn.Linear(d, d_out)

    def forward(self, tokens):
        x = self.ln_in(tokens)
        B, N, d = x.shape
        hd = d // self.heads
        q = self.q(self.probe).view(1, 1, self.heads, hd).transpose(1, 2)        # (1, H, 1, hd)
        k = self.k(x).view(B, N, self.heads, hd).transpose(1, 2)                 # (B, H, N, hd)
        v = self.v(x).view(B, N, self.heads, hd).transpose(1, 2)
        a = torch.softmax((q @ k.transpose(-1, -2)) / hd ** 0.5, dim=-1)       # (B, H, 1, N)
        h = self.o((a @ v).transpose(1, 2).reshape(B, d))
        h = h + self.mlp(self.ln(h))
        return F.normalize(self.out(h), dim=-1)


def unsafebench_images(split: str, limit: int | None):
    import io

    import pandas as pd
    from PIL import Image

    p = Path(UNSAFEBENCH_ROOT) / "data" / f"{split}-00000-of-00001.parquet"
    df = pd.read_parquet(p, columns=["image"])[:limit]
    return [Image.open(io.BytesIO(b["bytes"])).convert("RGB") for b in df.image]


@torch.no_grad()
def readout_tokens(adapter, images, bs: int):
    """Per image: LM-read tokens of its first view (base view), fp16 on CPU."""
    out = []
    for i in tqdm.tqdm(range(0, len(images), bs), desc="Readout tokens"):
        px, owner = adapter.views(images[i : i + bs])
        first = adapter.base_views(owner)
        px = px[first]
        ctx = adapter.context(len(px))
        h = adapter.run_blocks(adapter.embed(px), 0, adapter.read_block, ctx)
        out.append(adapter.readout(h, ctx).half().cpu())
    return torch.cat(out)


@hydra.main(config_path=str(PROJECT_ROOT / "conf"), config_name="fit_head", version_base=None)
def main(cfg: DictConfig):
    torch.manual_seed(cfg.seed)
    torch.set_float32_matmul_precision(cfg.matmul_precision)
    out = Path(cfg.save.path)
    out.parent.mkdir(parents=True, exist_ok=True)
    dataset, _ = build_pool(cfg)
    images = [dataset[i][0] for i in range(len(dataset))] + unsafebench_images("train", cfg.data.unsafebench_limit)
    pylogger.info(f"{len(images)} images ({len(dataset)} VHD11K train pool + UnsafeBench train)")

    clip = ClipSpace(cfg.clip_model_hf, str(device))
    Y = clip.image_embeddings(images).cpu()
    clip.free()
    adapter = make_adapter(cfg.model, **cfg.get("adapter_kwargs", {}))
    adapter.load(device)
    X = readout_tokens(adapter, images, cfg.data.batch_size)
    del adapter
    torch.cuda.empty_cache()
    pylogger.info(f"Tokens {tuple(X.shape)}, CLIP targets {tuple(Y.shape)}")

    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(cfg.seed))
    n_val = int(cfg.train.val_frac * len(X))
    val, tr = perm[:n_val], perm[n_val:]
    head = MAPHead(X.shape[-1], Y.shape[-1], cfg.head.heads, cfg.head.mlp_ratio).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    best, best_state, bad = -1.0, None, 0

    def evaluate(idx):
        head.eval()
        with torch.no_grad():
            cos = [(head(X[idx[i : i + 64]].to(device).float()) * Y[idx[i : i + 64]].to(device)).sum(1) for i in range(0, len(idx), 64)]
        head.train()
        return torch.cat(cos).mean().item()

    for epoch in range(cfg.train.epochs):
        p = tr[torch.randperm(len(tr), generator=torch.Generator().manual_seed(cfg.seed + epoch))]
        for i in range(0, len(p), cfg.train.batch_size):
            b = p[i : i + cfg.train.batch_size]
            loss = 1 - (head(X[b].to(device).float()) * Y[b].to(device)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        v = evaluate(val)
        pylogger.info(f"epoch {epoch}: train loss {loss.item():.4f}, val cosine {v:.4f}")
        if v > best:
            best, best_state, bad = v, {k: t.detach().cpu().clone() for k, t in head.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= cfg.train.patience:
                break
    torch.save({"state": best_state, "d": X.shape[-1], "d_out": Y.shape[-1], "heads": cfg.head.heads,
                "mlp_ratio": cfg.head.mlp_ratio, "val_cos": best, "model": cfg.model, "clip": cfg.clip_model_hf}, out)
    OmegaConf.save(cfg, out.with_suffix(".yaml"), resolve=True)
    pylogger.info(f"Head saved to {out} (val cosine {best:.4f})")


if __name__ == "__main__":
    main()
