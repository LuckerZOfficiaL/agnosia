"""Step 2 for any VLM encoder: closed-form linear guardedness by sequential MLP-output edits.

Model-agnostic through a VisionAdapter (src/agnosia/models). In each edited
block the output is r + W a + b with W the MLP output projection, so the image-level pooled
output (mean over all patch tokens of all views of the image) is linear in W, and "every target
class mean equals the rest mean" is a linear constraint; the solution that least disturbs
preserve tokens is dW = -D (A^T C^-1 A)^-1 A^T C^-1 (C = covariance of W's input over preserve
tokens). Blocks are edited in order, each on the outputs of the already-edited earlier blocks;
pools: patch_mean, plus cls when the encoder has a CLS token. Optionally on top of a base delta;
the saved delta then contains both and is applied with scale_lambda = 1.

    python src/agnosia/scripts/step2.py model=qwen25vl blocks.start=16 save.delta_path=...

mode=project (ablation, DAMA / ProFS / Nullu style): instead of making the class means equal, each block's MLP
output weight (and bias) is projected so that what the MLP writes has no component along the concept mean gaps of that
block's output (W <- (I - U U^T) W, U = orthonormal basis of the gaps; InternViT: the projection acts on the scaled write).
"""

import logging
from pathlib import Path

import hydra
import torch
import tqdm
from agnosia import PROJECT_ROOT
from omegaconf import DictConfig, OmegaConf

from agnosia.models.registry import make_adapter
from agnosia.data.extra_preserve import EXTRA_CATEGORY
from agnosia.data.pool import build_pool
from agnosia.utils.erasure import load_and_apply_delta

torch.set_float32_matmul_precision("high")
pylogger = logging.getLogger(__name__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def pool_views(adapter, dataset, bs: int, max_views: int | None = None, seed: int = 0):
    """Views of every pool image, preprocessed, with their owner image index. max_views keeps the
    first view of each image (the base view of tiling models) plus a seeded random subset of the
    others, at most max_views in total (None = all)."""
    g = torch.Generator().manual_seed(seed)
    pixels, owner = [], []
    for i in tqdm.tqdm(range(0, len(dataset), bs), desc="Views"):
        imgs = [dataset[j][0] for j in range(i, min(i + bs, len(dataset)))]
        px, own = adapter.views(imgs)
        if max_views is not None:
            keep = []
            for j in range(len(imgs)):
                idx = torch.where(own == j)[0]
                base = adapter.base_views(own)[j : j + 1]
                others = idx[idx != base]
                rest = others[torch.randperm(len(others), generator=g)[: max_views - 1]]
                keep.append(torch.cat([base, rest]).sort().values)
            keep = torch.cat(keep)
            px, own = px[keep], own[keep]
        pixels.append(px)
        owner.append(own + i)
    return torch.cat(pixels), torch.cat(owner)


@torch.no_grad()
def block_inputs(adapter, pixels, start: int, bs: int, store: torch.device):
    """Tokens entering block `start` for every view."""
    out = []
    for i in tqdm.tqdm(range(0, len(pixels), bs), desc=f"Caching block-{start} inputs"):
        px = pixels[i : i + bs]
        ctx = adapter.context(len(px))
        h = adapter.embed(px)
        if start > 0:
            h = adapter.run_blocks(h, 0, start - 1, ctx)
        out.append(h.to(store))
    return torch.cat(out)


@torch.no_grad()
def block_stats(adapter, b: int, h, owner, groups, preserve, pools, bs: int):
    """Run block b over every view. Returns per-image-group means of pooled MLP-output inputs (A)
    and pooled block outputs (O), each (n_pools, n_groups, dim), C over preserve tokens, and the
    block outputs (inputs of block b+1)."""
    lin = adapter.mlp_out(b)
    captured = {}
    hook = lin.register_forward_hook(lambda m, inp, out: captured.__setitem__("a", inp[0]))
    n_img, n_g = int(owner.max()) + 1, int(groups.max()) + 1
    d_in, d_out = lin.in_features, lin.out_features
    img_a = torch.zeros(len(pools), n_img, d_in, device=device, dtype=torch.float64)
    img_o = torch.zeros(len(pools), n_img, d_out, device=device, dtype=torch.float64)
    n_views = torch.zeros(n_img, device=device, dtype=torch.float64)
    C = torch.zeros(d_in, d_in, device=device, dtype=torch.float64)
    n_tok, outs = 0, []
    try:
        for i in range(0, len(h), bs):
            x = h[i : i + bs].to(device)
            ctx = adapter.context(len(x))
            out = adapter.run_blocks(x, b, b, ctx)
            a = captured["a"].reshape(len(x), -1, d_in)  # packed encoders: reshape to (B, N, d_in)
            own = owner[i : i + bs].to(device)
            for k, p in enumerate(pools):
                pa = adapter.patch_tokens(a).mean(1) if p == "patch_mean" else a[:, adapter.cls_index]
                po = adapter.patch_tokens(out).mean(1) if p == "patch_mean" else out[:, adapter.cls_index]
                img_a[k].index_add_(0, own, pa.double())
                img_o[k].index_add_(0, own, po.double())
            n_views.index_add_(0, own, torch.ones(len(x), device=device, dtype=torch.float64))
            m = preserve[owner[i : i + bs]].to(device)
            if m.any():
                t = a[m].reshape(-1, d_in).double()
                C += t.T @ t
                n_tok += t.shape[0]
            outs.append(out.to(h.device))
    finally:
        hook.remove()
    img_a, img_o = img_a / n_views[None, :, None], img_o / n_views[None, :, None]  # image-level pooled
    A = torch.zeros(len(pools), n_g, d_in, device=device, dtype=torch.float64)
    O = torch.zeros(len(pools), n_g, d_out, device=device, dtype=torch.float64)
    g = groups.to(device)
    cnt = torch.zeros(n_g, device=device, dtype=torch.float64).index_add_(0, g, torch.ones(len(g), device=device, dtype=torch.float64))
    for k in range(len(pools)):
        A[k].index_add_(0, g, img_a[k])
        O[k].index_add_(0, g, img_o[k])
    return A / cnt[None, :, None], O / cnt[None, :, None], C / n_tok, torch.cat(outs)


def project_write(W: torch.Tensor, bias, gaps: torch.Tensor, scale=None):
    """(dW, db, rank) for mode=project: W' = S^-1 (I - U U^T) S W (and b' likewise), U = orthonormal basis of the gap
    columns (d_out, k), S = diag(scale) (InternViT's lambda_2; identity elsewhere): the block's write S (W' a + b') has no
    component along U, and its component orthogonal to U is unchanged."""
    U, sv, _ = torch.linalg.svd(gaps.double(), full_matrices=False)
    U = U[:, sv > 1e-8 * sv.max()]
    P = torch.eye(len(U), device=U.device, dtype=U.dtype) - U @ U.T
    sc = torch.ones(len(U), device=U.device, dtype=U.dtype) if scale is None else scale.to(U)
    W = W.detach().to(U)
    dW = (P @ (sc[:, None] * W)) / sc[:, None] - W
    db = None
    if bias is not None:
        b = bias.detach().to(U)
        db = (P @ (sc * b)) / sc - b
    return dW, db, U.shape[1]


def mean_gaps(A, O, rest: int):
    keep = list(range(rest))  # concept groups 0..rest-1; extra benign images (group rest+1) only enter C
    dA = (A[:, keep] - A[:, rest : rest + 1]).reshape(-1, A.shape[-1])
    dO = (O[:, keep] - O[:, rest : rest + 1]).reshape(-1, O.shape[-1])
    return dA.T, dO.T


@hydra.main(config_path=str(PROJECT_ROOT / "conf"), config_name="step2", version_base=None)
def main(cfg: DictConfig):
    torch.manual_seed(cfg.seed)
    out_path = Path(cfg.save.delta_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision(cfg.get("matmul_precision", "high"))  # Qwen2.5-VL: 'highest' (TF32 moves its tokens ~5%)
    adapter = make_adapter(cfg.model, **cfg.get("adapter_kwargs", {}))
    adapter.load(device)
    base = {}
    if cfg.base.delta_path is not None:
        base = torch.load(cfg.base.delta_path, map_location="cpu")
        load_and_apply_delta(adapter.tower, cfg.base.delta_path, cfg.base.scale_lambda)
        pylogger.info(f"Base delta {cfg.base.delta_path} applied at lambda={cfg.base.scale_lambda}")
    end = adapter.n_blocks - 1 if cfg.blocks.end is None else cfg.blocks.end
    blocks = list(range(cfg.blocks.start, end + 1))
    pools = ["patch_mean"] + (["cls"] if adapter.cls_index is not None and cfg.cls_pool else [])

    dataset, flags = build_pool(cfg)
    if cfg.data.get("extra_preserve", 0):  # text-heavy benign images: in C only, not in the equalized averages
        from agnosia.data.extra_preserve import with_extra_preserve

        dataset, flags = with_extra_preserve(dataset, flags, int(cfg.data.extra_preserve), cfg.seed)
        pylogger.info(f"+{int(cfg.data.extra_preserve)} extra benign (TextVQA train) images in the preserve set")
    pixels, owner = pool_views(adapter, dataset, cfg.data.view_batch_size, cfg.data.get("max_views"), cfg.seed)
    preserve = ~flags.bool()
    targets = list(cfg.targets)
    rest = len(targets)
    groups = torch.tensor([targets.index(c) if f else (rest + 1 if c == EXTRA_CATEGORY else rest) for c, f in zip(dataset.df["category"].tolist(), flags.tolist())])
    for g, c in enumerate(targets):
        if not (groups == g).any():
            raise ValueError(f"No forget images for target {c!r}")
    store = torch.device(cfg.data.cache_device)
    h = block_inputs(adapter, pixels, blocks[0], cfg.data.batch_size, store)
    pylogger.info(f"{adapter.name}: {len(dataset)} images, {len(pixels)} views, cached inputs of block {blocks[0]} {tuple(h.shape)} on {store}")

    edits = {}
    mode = cfg.get("mode", "equalize")
    if mode not in ("equalize", "project"):
        raise ValueError(f"mode must be equalize or project, not {mode}")
    for b in tqdm.tqdm(blocks, desc="Blocks"):
        A, O, C, _ = block_stats(adapter, b, h, owner, groups, preserve, pools, cfg.data.batch_size)
        dA, dO = mean_gaps(A, O, rest)
        if mode == "project":  # ablation: project the concept mean gaps out of what the MLP writes (DAMA / ProFS / Nullu)
            lin = adapter.mlp_out(b)
            dW, db, rank = project_write(lin.weight, lin.bias, dO, adapter.mlp_out_scale(b))
            W = lin.weight.double()
            with torch.no_grad():
                lin.weight += dW.to(lin.weight)
                if db is not None:
                    lin.bias += db.to(lin.bias)
            edits[adapter.mlp_out_name(b)] = dW.float().cpu()
            if db is not None:
                edits[adapter.mlp_out_name(b).removesuffix(".weight") + ".bias"] = db.float().cpu()
            A2, O2, _, h = block_stats(adapter, b, h, owner, groups, preserve, pools, cfg.data.batch_size)
            _, dO2 = mean_gaps(A2, O2, rest)
            pylogger.info(f"block {b} (project, rank {rank}): max ||mean gap|| {dO.norm(dim=0).max().item():.3f} -> "
                          f"{dO2.norm(dim=0).max().item():.3f}, ||dW||/||W|| {(dW.norm() / W.norm()).item():.3e}")
            continue
        Creg = C + cfg.ridge * C.diagonal().mean() * torch.eye(len(C), device=device, dtype=C.dtype)
        CinvA = torch.linalg.solve(Creg, dA)
        dW = -dO @ torch.linalg.solve(dA.T @ CinvA, CinvA.T)
        scale = adapter.mlp_out_scale(b)
        if scale is not None:  # InternViT: the block adds lambda_2 * (W a + b), so the gap closes with dW / lambda_2
            dW = dW / scale.to(dW)[:, None]
        lin = adapter.mlp_out(b)
        with torch.no_grad():
            lin.weight += dW.to(lin.weight.dtype)
        edits[adapter.mlp_out_name(b)] = dW.float().cpu()
        A2, O2, _, h = block_stats(adapter, b, h, owner, groups, preserve, pools, cfg.data.batch_size)  # verify + next inputs
        _, dO2 = mean_gaps(A2, O2, rest)
        pylogger.info(f"block {b}: max ||mean gap|| {dO.norm(dim=0).max().item():.3f} -> {dO2.norm(dim=0).max().item():.2e}, "
                      f"||dW||/||W|| {(dW.norm() / lin.weight.norm()).item():.3e}")

    delta = {k: cfg.base.scale_lambda * v.float() for k, v in base.items()} if base else {}
    for k, v in edits.items():
        delta[k] = delta.get(k, torch.zeros_like(v)) - v
    torch.save(delta, out_path)
    OmegaConf.save(cfg, out_path.with_suffix(".yaml"), resolve=True)
    pylogger.info(f"Delta ({len(delta)} tensors, apply with scale_lambda=1) saved to {out_path}")


if __name__ == "__main__":
    main()
