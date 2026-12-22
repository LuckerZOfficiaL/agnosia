"""Difference-of-means subspace on the patch tokens LLaVA-1.5 reads (baseline "difference of means" on LLaVA-1.5).

u_c = mean over harmful images of concept c of the mean-pooled patch tokens of hidden_states[blocks.end + 1] (the
output of block 22, LLaVA's vision_feature_layer -2) minus the same mean over the harmless images (VHD11K decision
"no") of the train pool; Q = orthonormal basis of span(u_c), mu = mean patch token of the harmless images
(llava_tower.concept_subspace). Saved as {Q, mu, U, targets, objective}; the orthogonal projection
x - alpha Q Q^T (x - mu) is applied to every patch token at inference by caption_vhd11k.register_subspace_projection
(+model.subspace_path, +model.subspace_alpha), or folded into the projector by export_model.py --token-affine.

The paper's subspace is the patch_subspace side output of the step-1-style patch-token solve on blocks 18-22; this
script computes only that subspace (no solve), from the same pool and the same cached block-18 inputs.

    python src/agnosia/baselines/diffmean_fit.py save.path=outputs/deltas/BL_diffmean.subspace.pt
"""

import logging
from pathlib import Path

import hydra
import torch
from agnosia import PROJECT_ROOT
from omegaconf import DictConfig, OmegaConf

from agnosia.baselines.llava_tower import VisionTail, cache_tail_inputs, concept_subspace, pool_pixels
from agnosia.data.pool import build_pool
from agnosia.utils.encoders import LLaVAVisionEncoder

torch.set_float32_matmul_precision("high")
pylogger = logging.getLogger(__name__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@hydra.main(config_path=str(PROJECT_ROOT / "conf"), config_name="diffmean_fit", version_base=None)
def main(cfg: DictConfig):
    torch.manual_seed(cfg.seed)
    if cfg.objective != "patch_subspace":
        raise ValueError(f"diffmean_fit.py computes the patch_subspace objective only, not {cfg.objective!r}")
    out_path = Path(cfg.save.path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    encoder = LLaVAVisionEncoder(cfg.model_id, cfg.clip_model_hf)
    del encoder._llava  # keep only the vision tower
    encoder.free_text_model()
    vision_model = encoder.vision_tower.to(device).eval().vision_model
    image_processor = encoder._image_processor

    dataset, flags = build_pool(cfg)
    pixels, owner = pool_pixels(dataset, image_processor)
    flags = flags[owner]  # one row per view from here on
    meta = {k: [dataset.df[k].iloc[i] for i in owner.tolist()] for k in ("category", "decision")}
    h_cache = cache_tail_inputs(vision_model, pixels, cfg.blocks.start, cfg.data.cache_batch_size)
    pylogger.info(f"Cached tail inputs: {tuple(h_cache.shape)} ({len(dataset)} images)")

    tail = VisionTail(vision_model, cfg.blocks.start, cfg.blocks.end).eval()
    with torch.no_grad():  # the tail must reproduce what LLaVA reads
        px = pixels[:1].to(device)
        ref = vision_model(px, output_hidden_states=True).hidden_states[cfg.blocks.end + 1][:, 1:]
        err = ((tail(h_cache[:1]) - ref).norm() / ref.norm()).item()
    pylogger.info(f"VisionTail vs hidden_states[{cfg.blocks.end + 1}]: rel err {err:.2e}")
    # TF32 + batch-size noise is 1e-3..2e-2 on images with large activations; a wrong layer is ~0.3
    if err > 5e-2:
        raise RuntimeError(f"VisionTail does not reproduce hidden_states[{cfg.blocks.end + 1}] (rel err {err:.2e})")

    Q, mu, U = concept_subspace(tail, h_cache, flags, meta, list(cfg.targets), cfg.data.batch_size)
    saved = {"targets": list(cfg.targets), "objective": cfg.objective, "Q": Q.cpu(), "mu": mu.cpu(), "U": U.cpu()}
    torch.save(saved, out_path)
    OmegaConf.save(cfg, out_path.with_suffix(".yaml"), resolve=True)
    pylogger.info(f"Subspace (rank {Q.shape[1]}) saved to {out_path}")


if __name__ == "__main__":
    main()
