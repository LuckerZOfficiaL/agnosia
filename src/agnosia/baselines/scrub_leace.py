"""LEACE concept scrubbing inside the vision encoder (baseline for step 2).

Belrose et al.'s scrubbing, on the blocks step 2 edits: from blocks.start to the block the LM reads, fit one LEACE
eraser per block on the image-level block outputs (mean over patch tokens of all views; the CLS token gets its own
eraser when the encoder has one, as step 2's cls pool), each on the outputs left by the erasers of the earlier blocks.
Classes and pool as step 2 and leace_vlm.py (10 targets + the other VHD11K training images; text photos are not used),
covariance shrinkage 0.1 as leace_vlm.py. An eraser is affine on the residual stream, so it cannot be folded into the
block's weights (the skip path carries the concept too): it runs as forward hooks (scrub_hooks.py), in the HF LLaVA-1.5
scripts (model.scrub_path) and in the vLLM harness for every model (vlm_eval.py / cap_eval.py --scrub). Optionally on
top of a base delta (step 1), which the evaluation must then apply too (the step-1 export as the model).

    python src/agnosia/baselines/scrub_leace.py blocks.start=12 out=outputs/deltas/BL_l7_scrub_b12.scrub.pt \\
        [base.delta_path=outputs/edits/llava15-7b_step1.pt base.scale_lambda=30]
"""

import logging
from pathlib import Path

import hydra
import torch
import tqdm
from agnosia import PROJECT_ROOT
from omegaconf import DictConfig, OmegaConf

from agnosia.baselines.leace_vlm import fit_leace_shrunk
from agnosia.baselines.scrub_hooks import erase
from agnosia.models.registry import make_adapter
from agnosia.data.pool import build_pool
from agnosia.scripts.step2 import block_inputs, pool_views
from agnosia.utils.erasure import load_and_apply_delta

pylogger = logging.getLogger(__name__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pooled(adapter, out: torch.Tensor, pool: str) -> torch.Tensor:
    return adapter.patch_tokens(out).mean(1) if pool == "patch_mean" else out[:, adapter.cls_index]


def scrub_tokens(adapter, out: torch.Tensor, erasers: dict, alpha: float = 1.0) -> torch.Tensor:
    """Apply a block's erasers to its output tokens: the patch eraser to every non-CLS token, the CLS eraser to CLS."""
    dt = out.dtype
    x = out.float()
    cast = {p: {k: v.to(x.device, torch.float32) for k, v in e.items()} for p, e in erasers.items()}
    res = erase(x, cast["patch_mean"], alpha)
    if "cls" in cast:
        res[:, adapter.cls_index] = erase(x[:, adapter.cls_index], cast["cls"], alpha)
    return res.to(dt)


@torch.no_grad()
def image_outputs(adapter, b: int, h, owner, pools, bs: int):
    """Run block b over every view: image-level pooled outputs per pool (n_pools, n_img, d) and the raw outputs."""
    n_img = int(owner.max()) + 1
    feats, outs = None, []
    n_views = torch.zeros(n_img, device=device, dtype=torch.float64)
    for i in range(0, len(h), bs):
        x = h[i : i + bs].to(device)
        out = adapter.run_blocks(x, b, b, adapter.context(len(x)))
        own = owner[i : i + bs].to(device)
        if feats is None:
            feats = torch.zeros(len(pools), n_img, out.shape[-1], device=device, dtype=torch.float64)
        for k, p in enumerate(pools):
            feats[k].index_add_(0, own, pooled(adapter, out, p).double())
        n_views.index_add_(0, own, torch.ones(len(x), device=device, dtype=torch.float64))
        outs.append(out.to(h.device))
    return feats / n_views[None, :, None], torch.cat(outs)


def max_gap(X: torch.Tensor, groups: torch.Tensor, rest: int) -> float:
    """Largest norm of a target's class mean minus the rest mean (the quantity step 2 sets to zero)."""
    m0 = X[groups == rest].mean(0)
    return max((X[groups == g].mean(0) - m0).norm().item() for g in range(rest))


@torch.no_grad()
def fit_scrub(adapter, h, owner, groups, rest: int, blocks: list, pools: list, bs: int, shrinkage: float) -> dict:
    """Sequential LEACE fit: h = tokens entering blocks[0] (one row per view, owner = image index); groups 0..rest-1 =
    targets, rest = the other images. Returns {block: {pool: {Q, L, mu}}} (cpu, float32)."""
    Z = torch.nn.functional.one_hot(groups, rest + 1).double().to(device)
    g_dev = groups.to(device)
    erasers = {}
    for b in tqdm.tqdm(blocks, desc="Blocks"):
        X, out = image_outputs(adapter, b, h, owner, pools, bs)
        erasers[b] = {}
        for k, p in enumerate(pools):
            Q, L, mu = fit_leace_shrunk(X[k], Z, shrinkage=shrinkage)
            erasers[b][p] = {"Q": Q.float().cpu(), "L": L.float().cpu(), "mu": mu.float().cpu()}
        h = torch.cat([scrub_tokens(adapter, out[i : i + bs].to(device), erasers[b]).to(out.device)
                       for i in range(0, len(out), bs)])
        after = torch.zeros_like(X)
        for i in range(0, len(h), bs):  # pooled scrubbed outputs, to log the closed gap
            own = owner[i : i + bs].to(device)
            for k, p in enumerate(pools):
                after[k].index_add_(0, own, pooled(adapter, h[i : i + bs].to(device), p).double())
        after = after / torch.bincount(owner.to(device), minlength=X.shape[1])[None, :, None]
        pylogger.info(f"block {b}: max ||mean gap|| " + ", ".join(
            f"{p} {max_gap(X[k], g_dev, rest):.3f} -> {max_gap(after[k], g_dev, rest):.2e} (rank {erasers[b][p]['Q'].shape[1]})"
            for k, p in enumerate(pools)))
    return erasers


@hydra.main(config_path=str(PROJECT_ROOT / "conf"), config_name="scrub_leace", version_base=None)
def main(cfg: DictConfig):
    torch.manual_seed(cfg.seed)
    torch.set_float32_matmul_precision("highest")
    adapter = make_adapter(cfg.model, **cfg.get("adapter_kwargs", {}))
    adapter.load(device)
    if cfg.base.delta_path is not None:
        load_and_apply_delta(adapter.tower, cfg.base.delta_path, cfg.base.scale_lambda)
        pylogger.info(f"Base delta {cfg.base.delta_path} applied at lambda={cfg.base.scale_lambda}")
    end = adapter.read_block if cfg.blocks.end is None else cfg.blocks.end
    blocks = list(range(cfg.blocks.start, end + 1))
    pools = ["patch_mean"] + (["cls"] if adapter.cls_index is not None and cfg.cls_pool else [])

    dataset, flags = build_pool(cfg)
    pixels, owner = pool_views(adapter, dataset, cfg.data.view_batch_size, cfg.data.get("max_views"), cfg.seed)
    targets = list(cfg.targets)
    rest = len(targets)
    groups = torch.tensor([targets.index(c) if f else rest for c, f in zip(dataset.df["category"].tolist(), flags.tolist())])
    for g, c in enumerate(targets):
        if not (groups == g).any():
            raise ValueError(f"No forget images for target {c!r}")
    h = block_inputs(adapter, pixels, blocks[0], cfg.data.batch_size, torch.device(cfg.data.cache_device))
    pylogger.info(f"{adapter.name}: {len(dataset)} images, {len(pixels)} views, blocks {blocks}, pools {pools}")
    erasers = fit_scrub(adapter, h, owner, groups, rest, blocks, pools, cfg.data.batch_size, cfg.shrinkage)

    out_path = Path(cfg.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": adapter.name, "blocks": blocks, "pools": pools, "erasers": erasers,
                "base": OmegaConf.to_container(cfg.base)}, out_path)
    OmegaConf.save(cfg, out_path.with_suffix(".yaml"), resolve=True)
    pylogger.info(f"Scrubbing erasers ({len(blocks)} blocks) saved to {out_path}")


if __name__ == "__main__":
    main()
