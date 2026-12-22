"""LEACE eraser on the patch tokens LLaVA reads (baseline; Belrose et al., NeurIPS'23).

Fits the least-squares concept eraser r(x) = x - W^+ U U^T W (x - mu) on mean-pooled
hidden_states[vision_feature_layer] patch tokens of the VHD11K train pool (labels: the 10
targets one-hot, every other image = one 'rest' class), W = Sigma_xx^{-1/2}, U = orthonormal
basis of col(W Sigma_xz). Class-conditional means of the pooled feature are then equal on the
fit pool, so no linear probe on it beats a constant there. Applied to every patch token at
inference by caption_vhd11k.register_subspace_projection (pooling commutes with the affine map);
saved as {Q = W U, L = W^+ U, mu}. Training-free, activation-level, no weight edit.

    python src/agnosia/baselines/leace_fit.py save.path=outputs/deltas/BL_leace.subspace.pt
"""

import logging
from pathlib import Path

import hydra
import torch
from agnosia import PROJECT_ROOT
from omegaconf import DictConfig, OmegaConf

from agnosia.baselines.llava_tower import pool_pixels
from agnosia.data.pool import build_pool
from agnosia.utils.encoders import LLaVAVisionEncoder

torch.set_float32_matmul_precision("high")  # TF32 matmuls: the precision of the paper's runs
pylogger = logging.getLogger(__name__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def pooled_features(vision_model, pixels, layer: int, bs: int) -> torch.Tensor:
    out = []
    for i in range(0, len(pixels), bs):
        h = vision_model(pixels[i : i + bs].to(device), output_hidden_states=True).hidden_states[layer]
        out.append(h[:, 1:].double().mean(1))
    return torch.cat(out)


def fit_leace(X: torch.Tensor, Z: torch.Tensor, tol: float):
    """X (n, d), Z (n, K) one-hot. Returns Q = W U, L = W^+ U (d, k), mu (d,)."""
    mu = X.mean(0)
    Xc, Zc = X - mu, Z - Z.mean(0)
    sxx = Xc.T @ Xc / len(X)
    sxz = Xc.T @ Zc / len(X)
    evals, V = torch.linalg.eigh(sxx)
    keep = evals > tol * evals.max()
    W = (V[:, keep] * evals[keep].rsqrt()) @ V[:, keep].T
    Wp = (V[:, keep] * evals[keep].sqrt()) @ V[:, keep].T
    U, S, _ = torch.linalg.svd(W @ sxz, full_matrices=False)
    U = U[:, S > tol * S.max()]
    return W @ U, Wp @ U, mu


@hydra.main(config_path=str(PROJECT_ROOT / "conf"), config_name="leace_fit", version_base=None)
def main(cfg: DictConfig):
    encoder = LLaVAVisionEncoder(cfg.model_id, cfg.clip_model_hf)
    layer = encoder._llava.config.vision_feature_layer
    del encoder._llava
    encoder.free_text_model()
    vision_model = encoder.vision_tower.to(device).float().eval().vision_model
    n_hidden = len(vision_model.encoder.layers) + 1

    dataset, flags = build_pool(cfg)
    pixels, owner = pool_pixels(dataset, encoder._image_processor)
    if not torch.equal(owner, torch.arange(len(owner))):
        raise ValueError("leace_fit expects one view per image")
    targets = list(cfg.targets)
    groups = torch.tensor([targets.index(c) if f else len(targets)
                           for c, f in zip(dataset.df["category"].tolist(), flags.tolist())])
    Z = torch.nn.functional.one_hot(groups, len(targets) + 1).double().to(device)

    X = pooled_features(vision_model, pixels, layer, cfg.data.cache_batch_size)
    Q, L, mu = fit_leace(X, Z, cfg.tol)
    Xe = X - ((X - mu) @ Q) @ L.T  # in-sample check: every class mean equals the overall mean
    gap = max(((Xe[groups.to(device) == g].mean(0) - Xe.mean(0)).norm() for g in range(len(targets) + 1))).item()
    pylogger.info(f"LEACE at hidden_states[{layer % n_hidden}]: rank {Q.shape[1]}, in-sample max class-mean gap "
                  f"{gap:.2e} (before: {max(((X[groups.to(device) == g].mean(0) - X.mean(0)).norm() for g in range(len(targets) + 1))).item():.3f})")

    out = Path(cfg.save.path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"Q": Q.float().cpu(), "L": L.float().cpu(), "mu": mu.float().cpu(), "kind": "leace",
                "layer": layer, "targets": targets}, out)
    OmegaConf.save(cfg, out.with_suffix(".yaml"), resolve=True)
    pylogger.info(f"Saved {out}")


if __name__ == "__main__":
    main()
