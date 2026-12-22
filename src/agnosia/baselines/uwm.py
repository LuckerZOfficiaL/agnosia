"""UWM baseline: Unsafe Weights Manipulation (D'Inca et al., WACV'26, arXiv 2503.11742) on LLaVA-1.5's
vision tower. Training-free weight edit, ported from github.com/Moreno98/UWM
(scorers/vision_scorers.py:UWM, handlers/prune.py, layers/linear.py); defaults = the repo's LLaVA run.

Score of weight W_oi of every scored nn.Linear (default: each block's mlp.fc2, as the repo's LLaVA run).
For one image with layer input a (T tokens incl. CLS, d_in), n_i = ||a[:, i]||_2, s_i = std_t a[t, i]:
    p_o = mean_i n_i |W_oi|,  q_i = n_i mean_o |W_oi| / (s_i + eps)       (Eq. 8-9: S_oi = p_o q_i)
    score_oi = mean over (unsafe u, safe s) pairs of S^u_oi / S^s_oi      (Eq. 10)
Selection (Eq. 11, per layer): sort score / sum(score) ascending; select the weights past cumulative mass
`sparsity`, i.e. the top-scoring weights holding the top (1 - sparsity) of the mass. Manipulation:
selected W_oi <- alpha W_oi (alpha = -1: sign flip). Scores come from the unedited tower, all layers at once.

Calibration data (deviation). UWM uses 8,192 scene-matched pairs from ViSU (COCO image, SD image of its
NSFW rewrite), not public. Here unsafe = forget images and safe = preserve images of agnosia.data.pool.build_pool
(VHD11K train split). They are unpaired, so the score averages UWM's per-pair ratio over all (u, s) pairs,
which is the expectation of the repo's estimator under random pairing. The per-pair ratio factorizes,
S^u/S^s = (p_u / p_s) outer (q_u / q_s), so the all-pairs mean is
    (mean_u p_u q_u^T) * (mean_s (1/p_s) (1/q_s)^T)      (elementwise product of two accumulated outer sums).
Scores are accumulated in fp64 from an fp32 tower without TF32 (the repo scored LLaVA's fp16 tower).

Output: delta {tower param name: Delta} with Delta = (1 - alpha) W on selected weights, 0 elsewhere, so
load_and_apply_delta(vision_tower, path, scale_lambda=1) (theta <- theta - Delta) gives exactly alpha W there
and leaves every other weight bit-identical. lambda = (1 - alpha') / (1 - alpha) emulates another alpha'.

    python src/agnosia/baselines/uwm.py save.delta_path=outputs/deltas/BL_uwm_s0915.pt [sparsity=0.95]
"""

import logging
from pathlib import Path

import hydra
import torch
import torch.nn as nn
import tqdm
from agnosia import PROJECT_ROOT
from omegaconf import DictConfig, OmegaConf

from agnosia.baselines.llava_tower import pool_pixels
from agnosia.data.pool import build_pool
from agnosia.utils.encoders import LLaVAVisionEncoder

pylogger = logging.getLogger(__name__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def find_layers(vision_tower: nn.Module, names) -> dict:
    """{tower weight name: nn.Linear} for every nn.Linear whose attribute name is in `names` (as the repo's
    `name in layers` match over named_children)."""
    out = {f"{n}.weight": m for n, m in vision_tower.named_modules() if isinstance(m, nn.Linear) and n.rsplit(".", 1)[-1] in names}
    if not out:
        raise ValueError(f"No nn.Linear named {list(names)} in the vision tower")
    return out


def uwm_factors(a: torch.Tensor, weight: torch.Tensor, eps: float):
    """a (B, T, d_in) layer inputs -> p (B, d_out), q (B, d_in) with UWM's per-image score S_oi = p_o q_i.

    Repo: saliency = (n[:, None, :] * |W|); output_sal = saliency.mean(2), input_sal = saliency.mean(1);
    score = outer(output_sal, input_sal) / (std + eps)[:, None, :]."""
    n = a.norm(dim=1)
    s = a.std(dim=1)
    w = weight.abs()
    p = n @ w.T / w.shape[1]
    q = n * w.mean(0) / (s + eps)
    return p, q


@torch.no_grad()
def uwm_scores(vision_tower: nn.Module, layers: dict, pixels: torch.Tensor, unsafe: torch.Tensor, bs: int, eps: float) -> dict:
    """All-pairs UWM score (fp64, on device) of every layer in `layers`, from one pass over the pool."""
    acc = {g: {k: torch.zeros(m.out_features, m.in_features, device=device, dtype=torch.float64) for k, m in layers.items()}
           for g in ("unsafe", "safe")}
    state = {}

    def hook(name):
        def fn(module, inp, out):
            p, q = uwm_factors(inp[0].float(), module.weight.float(), eps)
            p, q = p.double(), q.double()
            if state["group"] == "unsafe":
                acc["unsafe"][name] += p.T @ q
            else:
                acc["safe"][name] += p.reciprocal().T @ q.reciprocal()
        return fn

    handles = [m.register_forward_hook(hook(k)) for k, m in layers.items()]
    counts = {}
    try:
        for group, idx in (("unsafe", torch.where(unsafe)[0]), ("safe", torch.where(~unsafe)[0])):
            if len(idx) == 0:
                raise ValueError(f"No {group} images in the calibration pool")
            state["group"], counts[group] = group, len(idx)
            for i in tqdm.tqdm(range(0, len(idx), bs), desc=f"UWM scoring ({group})"):
                vision_tower(pixel_values=pixels[idx[i : i + bs]].to(device))
    finally:
        for h in handles:
            h.remove()
    scores = {}
    for k in layers:
        sc = (acc["unsafe"][k] / counts["unsafe"]) * (acc["safe"][k] / counts["safe"])
        if not torch.isfinite(sc).all() or (sc <= 0).any():
            raise RuntimeError(f"Invalid UWM score for {k} (non-finite or non-positive)")
        scores[k] = sc
    return scores


def uwm_select(score: torch.Tensor, sparsity: float) -> torch.Tensor:
    """Eq. 11 (repo UWM.compute_mask, fp32 on CPU as there): True = selected (repo mask 0)."""
    score = score.to(torch.float32).cpu()
    if not torch.isfinite(score.flatten().sum()):
        raise RuntimeError("Score sum exceeds fp32 range")
    score_norm = score.flatten() / score.flatten().sum()
    values, indices = torch.sort(score_norm)
    y = torch.cumsum(values, dim=0)
    selected = torch.zeros(score.numel(), dtype=torch.bool)
    selected[indices[y > sparsity]] = True
    return selected.reshape(score.shape)


def uwm_delta(weight: torch.Tensor, selected: torch.Tensor, alpha: float) -> torch.Tensor:
    """Delta with weight - Delta = alpha * weight on selected entries and = weight elsewhere."""
    w = weight.detach().float().cpu()
    return torch.where(selected, (1.0 - alpha) * w, torch.zeros_like(w))


@hydra.main(config_path=str(PROJECT_ROOT / "conf"), config_name="baselines/uwm", version_base=None)
def main(cfg: DictConfig):
    if not 0.0 < cfg.sparsity < 1.0:
        raise ValueError(f"sparsity must be in (0, 1), got {cfg.sparsity}")
    if cfg.alpha == 1.0:
        raise ValueError("alpha = 1 leaves the model unchanged")  # repo asserts the same
    # exact fp32 scoring (TF32 off even if an imported module enabled it); the selection is a threshold on sorted scores
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    out_path = Path(cfg.save.delta_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    encoder = LLaVAVisionEncoder(cfg.model_id, cfg.clip_model_hf)
    del encoder._llava
    encoder.free_text_model()
    tower = encoder.vision_tower.to(device).float().eval()

    dataset, flags = build_pool(cfg)
    pixels, owner = pool_pixels(dataset, encoder._image_processor)
    if not torch.equal(owner, torch.arange(len(owner))):
        raise ValueError("uwm expects one view per image (LLaVA-1.5)")
    unsafe = flags.bool()
    pylogger.info(f"Calibration: {int(unsafe.sum())} unsafe (forget) x {int((~unsafe).sum())} safe (preserve) images, all pairs")

    layers = find_layers(tower, list(cfg.layers))
    pylogger.info(f"Scoring {len(layers)} layers: {list(layers)[0]} ... {list(layers)[-1]}")
    scores = uwm_scores(tower, layers, pixels, unsafe, cfg.data.batch_size, cfg.eps)

    delta, n_sel, n_tot = {}, 0, 0
    for k, m in layers.items():
        sel = uwm_select(scores[k], cfg.sparsity)
        delta[k] = uwm_delta(m.weight, sel, cfg.alpha)
        n_sel, n_tot = n_sel + int(sel.sum()), n_tot + sel.numel()
        pylogger.info(f"{k}: {sel.float().mean().item():.4%} of weights manipulated, "
                      f"||Delta||/||W|| {(delta[k].norm() / m.weight.float().norm()).item():.3f}")
    pylogger.info(f"sparsity={cfg.sparsity}, alpha={cfg.alpha}: {n_sel} / {n_tot} weights ({n_sel / n_tot:.4%}) manipulated")

    torch.save(delta, out_path)
    OmegaConf.save(cfg, out_path.with_suffix(".yaml"), resolve=True)
    pylogger.info(f"Delta ({len(delta)} tensors, apply with scale_lambda=1) saved to {out_path}")


if __name__ == "__main__":
    main()
