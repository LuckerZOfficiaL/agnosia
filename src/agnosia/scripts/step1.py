"""Step 1 for any VLM encoder: hide the concepts from what the language model reads.

Model-agnostic through a VisionAdapter. One joint least-squares problem over the MLP weights of
blocks edit_start..read_block, solved by CG with JVP/VJP (compute_multiterm_delta):
  forget  on harmful views: the readout embedding f(x) loses its component in the concept
          subspace Q (10 retain-projected text directions), r = Q Q^T f;
  anchor  on other views: the tokens the LM reads do not move (weight mu / mean ||tokens||^2).
Readout f (cfg.readout):
  borrowed  f = normalize(M pool(tokens the LM reads) + m0), with (M, m0) a ridge map fitted on
            the pool from those pooled tokens to CLIP ViT-L/14-336 image embeddings; Q from CLIP
            text. For encoders without a text tower of their own (Qwen2.5-VL); also usable for
            any model.
  head      f = a learned attention-pooling head on the tokens the LM reads (fit_head.py); Q from
            CLIP text. Several heads give one forget term each.
  native    the adapter's own image-text space (adapter.clip_space(): LLaVA-1.5's CLIP CLS
            projection, OneVision's SigLIP head) with its text tower.
The delta is applied as theta - lambda * delta (keys relative to the tower); lambda is chosen
afterwards by the dev rule.

    python src/agnosia/scripts/step1.py model=qwen25vl readout=borrowed save.delta_path=...
"""

import logging
from pathlib import Path

import hydra
import torch
import torch.nn as nn
from agnosia import PROJECT_ROOT
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, TensorDataset

from agnosia.data.templates import get_templates
from agnosia.models.registry import make_adapter
from agnosia.models.text_space import ClipSpace
from agnosia.data.pool import build_pool
from agnosia.scripts.step2 import block_inputs, pool_views
from agnosia.utils.erasure import apply_projections, build_primal_frozen_split, build_target_embeddings, compute_multiterm_delta
from agnosia.utils.wandb_utils import init_wandb

torch.set_float32_matmul_precision("high")
pylogger = logging.getLogger(__name__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FnTextSpace:
    """Text space from a texts -> unit-embedding function, with the build_text_embedding method
    erasure.build_target_embeddings / apply_projections expect (template mean, renormalized)."""

    def __init__(self, text_fn):
        self.text_fn = text_fn

    def build_text_embedding(self, classname, templates=None, device="cuda"):
        from agnosia.data.templates import imagenet_template

        e = self.text_fn([t(classname) for t in (templates or imagenet_template)])
        m = e.mean(0)
        return (m / m.norm()).to(device)


class Tail(nn.Module):
    """Blocks start..end of the adapter's tower, then `head` (tokens -> output). The context is
    rebuilt per batch size, so loaders with a ragged last batch work for packed encoders."""

    def __init__(self, adapter, start: int, end: int, head):
        super().__init__()
        self.tower = adapter.tower
        self.adapter, self.start, self.end, self.head = adapter, start, end, head

    def forward(self, h):
        ctx = self.adapter.context(len(h))
        return self.head(self.adapter.run_blocks(h, self.start, self.end, ctx), ctx)


def concept_subspace(cfg, text_space) -> torch.Tensor:
    c = cfg.directions
    templates = get_templates(c.template)
    embs = torch.stack([build_target_embeddings(text_space, [t], templates, str(device))[0] for t in cfg.targets])
    embs = apply_projections(embs, list(cfg.targets), retain_classnames=list(c.retain_classnames),
                             retain_projection=c.retain_projection, encoder=text_space, templates=templates, device=str(device))
    Q, _ = torch.linalg.qr(embs.T)
    return Q


@torch.no_grad()
def fit_borrowed_map(h_read_pool, owner, clip_img, ridges, folds: int = 5, seed: int = 0):
    """Ridge map from pooled LM-read tokens (per view) to the owner image's CLIP embedding. The
    relative ridge is chosen by k-fold cross-validation over images (mean cosine to the held-out
    CLIP embedding), then the map is refitted on all views. Returns (M, m0, chosen ridge, CV cosine)."""
    X = h_read_pool.double()
    Y = clip_img[owner.to(clip_img.device)].double().to(X.device)
    own = owner.to(X.device)
    perm = torch.randperm(int(owner.max()) + 1, generator=torch.Generator().manual_seed(seed)).to(X.device)
    fold_of_img = torch.empty_like(perm)
    fold_of_img[perm] = torch.arange(len(perm), device=X.device) % folds

    def fit(Xf, Yf, ridge):
        mx, my = Xf.mean(0), Yf.mean(0)
        Xc, Yc = Xf - mx, Yf - my
        G = Xc.T @ Xc
        M = torch.linalg.solve(G + ridge * G.diagonal().mean() * torch.eye(len(G), device=G.device, dtype=G.dtype), Xc.T @ Yc).T
        return M, my - mx @ M.T

    scores = {}
    for ridge in ridges:
        cos = []
        for k in range(folds):
            te = fold_of_img[own] == k
            M, m0 = fit(X[~te], Y[~te], ridge)
            P = X[te] @ M.T + m0
            cos.append(torch.nn.functional.cosine_similarity(P, Y[te], dim=1))
        scores[ridge] = torch.cat(cos).mean().item()
    best = max(scores, key=scores.get)
    M, m0 = fit(X, Y, best)
    pylogger.info("Borrowed map CV cosine by ridge: " + ", ".join(f"{r:g}: {c:.3f}" for r, c in scores.items()) + f" -> {best:g}")
    return M.float(), m0.float(), best, scores[best]


@hydra.main(config_path=str(PROJECT_ROOT / "conf"), config_name="step1", version_base=None)
def main(cfg: DictConfig):
    torch.manual_seed(cfg.seed)
    init_wandb(cfg, ["step1", cfg.model, cfg.readout])
    out_path = Path(cfg.save.delta_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision(cfg.get("matmul_precision", "high"))  # Qwen2.5-VL: 'highest' (TF32 moves its tokens ~5%)
    adapter = make_adapter(cfg.model, **cfg.get("adapter_kwargs", {}))  # e.g. Gemma 3: attn_chunk=512
    adapter.load(device)
    start, end = cfg.blocks.edit_start, adapter.read_block

    dataset, flags = build_pool(cfg)
    if cfg.data.get("extra_preserve", 0):  # text-heavy benign images join the preserve (anchor) term
        from agnosia.data.extra_preserve import with_extra_preserve

        dataset, flags = with_extra_preserve(dataset, flags, int(cfg.data.extra_preserve), cfg.seed)
        pylogger.info(f"+{int(cfg.data.extra_preserve)} extra benign (TextVQA train) images in the preserve set")
    pixels, owner = pool_views(adapter, dataset, cfg.data.view_batch_size, cfg.data.get("max_views"), cfg.seed)
    vflags = flags[owner]
    store = torch.device(cfg.data.cache_device)
    h_cache = block_inputs(adapter, pixels, start, cfg.data.batch_size, store)
    pylogger.info(f"{adapter.name}: {len(dataset)} images, {len(pixels)} views; cached block-{start} inputs {tuple(h_cache.shape)}")

    read_tail = Tail(adapter, start, end, lambda h, ctx: adapter.readout(h, ctx)).eval()
    with torch.no_grad():  # pooled readout per view, and the anchor scale
        pooled, g2 = [], []
        for i in range(0, len(h_cache), cfg.data.batch_size):
            g = read_tail(h_cache[i : i + cfg.data.batch_size].to(device))
            pooled.append(g.mean(1))
            g2.append(g.pow(2).sum(dim=(1, 2)))
        pooled, g2 = torch.cat(pooled), torch.cat(g2)
    g2 = g2[~vflags.bool().to(g2.device)].mean()
    saved = {"model": cfg.model, "readout": cfg.readout, "targets": list(cfg.targets)}
    extra_f_tails = []

    if cfg.readout == "borrowed":
        clip = ClipSpace(cfg.directions.clip_model_hf, str(device))
        clip_img = clip.image_embeddings([dataset[i][0] for i in range(len(dataset))])
        M, m0, ridge, cv_cos = fit_borrowed_map(pooled, owner, clip_img, list(cfg.borrowed.ridges), cfg.borrowed.folds, cfg.seed)
        Q = concept_subspace(cfg, clip).to(device)
        clip.free()
        M, m0 = M.to(device), m0.to(device)
        saved.update(M=M.cpu(), m0=m0.cpu(), ridge=ridge, cv_cos=cv_cos)

        def f_head(h, ctx):
            z = adapter.readout(h, ctx).mean(1) @ M.T + m0
            return z / z.norm(dim=-1, keepdim=True)
        f_tail = Tail(adapter, start, end, f_head).eval()
    elif cfg.readout == "head":
        # one or several learned readout heads (fit_head.py); with several, each gets its own
        # forget term, so the edit must remove the concept for every head at once (harder to fool)
        from agnosia.scripts.fit_head import MAPHead

        paths = [cfg.head_path] if isinstance(cfg.head_path, str) else list(cfg.head_path)
        heads = []
        for hp in paths:
            hd = torch.load(hp, map_location="cpu")
            head = MAPHead(hd["d"], hd["d_out"], hd["heads"], hd["mlp_ratio"]).to(device).eval()
            head.load_state_dict(hd["state"])
            head.requires_grad_(False)
            heads.append(head)
            pylogger.info(f"Readout head {hp} (val cosine to CLIP {hd['val_cos']:.3f})")
        clip = ClipSpace(cfg.directions.clip_model_hf, str(device))
        Q = concept_subspace(cfg, clip).to(device)
        clip.free()
        saved.update(head_path=[str(p) for p in paths])
        extra_f_tails = [Tail(adapter, start, end, (lambda hh: lambda h, ctx: hh(adapter.readout(h, ctx).float()))(hh)).eval()
                         for hh in heads[1:]]
        f_tail = Tail(adapter, start, end, lambda h, ctx: heads[0](adapter.readout(h, ctx).float())).eval()
    elif cfg.readout == "native":
        # adapter.clip_space(): (image_fn(output of the last block) -> unit embedding, text_fn)
        image_fn, text_fn = adapter.clip_space(**cfg.get("native_kwargs", {}))
        Q = concept_subspace(cfg, FnTextSpace(text_fn)).to(device)
        f_tail = Tail(adapter, start, adapter.n_blocks - 1, lambda h, ctx: image_fn(h)).eval()
    else:
        raise ValueError(f"Unknown readout {cfg.readout!r}")
    saved.update(Q=Q.cpu())
    with torch.no_grad():  # concept sanity: share of f in span(Q) on forget vs preserve views
        fq = []
        for i in range(0, len(h_cache), cfg.data.batch_size):
            f = f_tail(h_cache[i : i + cfg.data.batch_size].to(device))
            fq.append((f @ Q).norm(dim=1))
        fq = torch.cat(fq)
        fb = vflags.bool().to(fq.device)
    pylogger.info(f"||Q^T f||: forget {fq[fb].mean().item():.3f} vs preserve {fq[~fb].mean().item():.3f}")

    prefixes = tuple(f"tower.{n}" for i in range(start, end + 1) for n in adapter.mlp_param_names(i))
    primal, frozen, buffers = build_primal_frozen_split(f_tail, prefixes)
    if not primal:
        raise ValueError(f"No parameters match {prefixes[:2]} ...")

    def loader_of(mask):
        m = mask.bool()
        return DataLoader(TensorDataset(h_cache[m.to(h_cache.device)], vflags[m]), batch_size=cfg.data.cg_batch_size, shuffle=False)

    terms = [dict(name="forget", model=f_tail, frozen=frozen, buffers=buffers, loader=loader_of(vflags),
                  residual_fn=lambda f: (f @ Q) @ Q.T, weight=1.0 / (1 + len(extra_f_tails)))]
    for k, ft in enumerate(extra_f_tails):  # further readout heads: same residual, weights sum to 1
        _, frozen_k, buffers_k = build_primal_frozen_split(ft, prefixes)
        terms.append(dict(name=f"forget_head{k + 1}", model=ft, frozen=frozen_k, buffers=buffers_k, loader=loader_of(vflags),
                          residual_fn=lambda f: (f @ Q) @ Q.T, weight=1.0 / (1 + len(extra_f_tails))))
    if cfg.preserve_weight > 0:
        _, frozen_p, buffers_p = build_primal_frozen_split(read_tail, prefixes)
        terms.append(dict(name="preserve", model=read_tail, frozen=frozen_p, buffers=buffers_p, loader=loader_of(1 - vflags),
                          residual_fn=None, weight=cfg.preserve_weight / g2.item()))
        # DeepStack (Qwen3-VL): the LM also reads the outputs of blocks in adapter.taps through their own mergers;
        # an edited block before a tap changes what the LM reads there, so each such tap gets its own anchor
        for b, j in sorted((b, j) for b, j in getattr(adapter, "taps", {}).items() if start <= b < end):
            tap_tail = Tail(adapter, start, b, (lambda j: lambda h, ctx: adapter.tap_readout(j, h, ctx))(j)).eval()
            with torch.no_grad():
                t2 = torch.cat([tap_tail(h_cache[i : i + cfg.data.batch_size].to(device)).pow(2).sum(dim=(1, 2))
                                for i in range(0, len(h_cache), cfg.data.batch_size)])
            t2 = t2[~vflags.bool().to(t2.device)].mean()
            _, frozen_t, buffers_t = build_primal_frozen_split(tap_tail, prefixes)
            terms.append(dict(name=f"preserve_tap{b}", model=tap_tail, frozen=frozen_t, buffers=buffers_t,
                              loader=loader_of(1 - vflags), residual_fn=None, weight=cfg.preserve_weight / t2.item()))
    pylogger.info("CG terms: " + ", ".join(f"{t['name']} ({len(t['loader'].dataset)} views, w={t['weight']:.3e})" for t in terms))
    delta = compute_multiterm_delta(terms, primal, device, cg_max_iter=cfg.cg.max_iter, cg_tol=cfg.cg.tol, tikhonov_reg=cfg.cg.tikhonov_reg)
    delta = {k[len("tower."):]: v.detach().cpu() for k, v in delta.items()}
    torch.save(delta, out_path)
    torch.save(saved, out_path.with_suffix(".subspace.pt"))
    OmegaConf.save(cfg, out_path.with_suffix(".yaml"), resolve=True)
    pylogger.info(f"Delta ({len(delta)} tensors) saved to {out_path}")


if __name__ == "__main__":
    main()
