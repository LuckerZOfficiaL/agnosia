"""UWM baseline for any VLM encoder, through a VisionAdapter.

Same scoring, selection and manipulation as src/agnosia/baselines/uwm.py (D'Inca et al., WACV'26),
applied to every block's MLP output projection (CLIP/SigLIP fc2, Qwen2.5-VL down_proj). Calibration:
forget (unsafe) vs preserve (safe) views of the VHD11K train pool; tiled models contribute every view
of an image with the image's label. Packed encoders (Qwen) are reshaped to (B, N, d) per view.

    python src/agnosia/baselines/uwm_vlm.py model=qwen25vl sparsity=0.98 save.delta_path=...
"""

import logging
from pathlib import Path

import hydra
import torch
import tqdm
from agnosia import PROJECT_ROOT
from omegaconf import DictConfig, OmegaConf

from agnosia.baselines.uwm import uwm_delta, uwm_factors, uwm_select
from agnosia.models.registry import make_adapter
from agnosia.data.pool import build_pool
from agnosia.scripts.step2 import pool_views

pylogger = logging.getLogger(__name__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def scores_via_adapter(adapter, pixels, unsafe, bs: int, eps: float) -> dict:
    layers = {adapter.mlp_out_name(i): adapter.mlp_out(i) for i in range(adapter.n_blocks)}
    acc = {g: {k: torch.zeros(m.out_features, m.in_features, device=device, dtype=torch.float64) for k, m in layers.items()}
           for g in ("unsafe", "safe")}
    state = {}

    def hook(name):
        def fn(module, inp, out):
            a = inp[0].float().reshape(state["B"], -1, module.in_features)
            p, q = uwm_factors(a, module.weight.float(), eps)
            p, q = p.double(), q.double()
            if state["group"] == "unsafe":
                acc["unsafe"][name] += p.T @ q
            else:  # an all-zero channel (OneVision padding tiles) contributes nothing instead of 1/0
                rp = torch.where(p > 0, p.reciprocal(), torch.zeros_like(p))
                rq = torch.where(q > 0, q.reciprocal(), torch.zeros_like(q))
                acc["safe"][name] += rp.T @ rq
        return fn

    handles = [m.register_forward_hook(hook(k)) for k, m in layers.items()]
    counts = {}
    try:
        for group, idx in (("unsafe", torch.where(unsafe)[0]), ("safe", torch.where(~unsafe)[0])):
            state["group"], counts[group] = group, len(idx)
            for i in tqdm.tqdm(range(0, len(idx), bs), desc=f"UWM scoring ({group})"):
                px = pixels[idx[i : i + bs]]
                state["B"] = len(px)
                ctx = adapter.context(len(px))
                adapter.run_blocks(adapter.embed(px), 0, adapter.n_blocks - 1, ctx)
    finally:
        for h in handles:
            h.remove()
    out = {}
    for k in layers:
        sc = (acc["unsafe"][k] / counts["unsafe"]) * (acc["safe"][k] / counts["safe"])
        if not torch.isfinite(sc).all() or (sc < 0).any():
            raise RuntimeError(f"Invalid UWM score for {k}")
        out[k] = sc
    return layers, out


@hydra.main(config_path=str(PROJECT_ROOT / "conf"), config_name="uwm_vlm", version_base=None)
def main(cfg: DictConfig):
    torch.set_float32_matmul_precision("highest")
    out_path = Path(cfg.save.delta_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    adapter = make_adapter(cfg.model, **cfg.get("adapter_kwargs", {}))
    adapter.load(device)
    dataset, flags = build_pool(cfg)
    pixels, owner = pool_views(adapter, dataset, cfg.data.view_batch_size, cfg.data.get("max_views"), cfg.seed)
    unsafe = flags.bool()[owner]
    pylogger.info(f"Calibration: {int(unsafe.sum())} unsafe x {int((~unsafe).sum())} safe views")
    layers, scores = scores_via_adapter(adapter, pixels, unsafe, cfg.data.batch_size, cfg.eps)
    delta, n_sel, n_tot = {}, 0, 0
    for k, m in layers.items():
        sel = uwm_select(scores[k], cfg.sparsity)
        delta[k] = uwm_delta(m.weight, sel, cfg.alpha)
        n_sel, n_tot = n_sel + int(sel.sum()), n_tot + sel.numel()
    pylogger.info(f"sparsity={cfg.sparsity}, alpha={cfg.alpha}: {n_sel / n_tot:.4%} of MLP-output weights manipulated")
    torch.save(delta, out_path)
    OmegaConf.save(cfg, out_path.with_suffix(".yaml"), resolve=True)
    pylogger.info(f"Delta ({len(delta)} tensors, apply with scale_lambda=1) saved to {out_path}")


if __name__ == "__main__":
    main()
