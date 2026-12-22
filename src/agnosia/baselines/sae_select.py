"""Latent selection for the SAE clamping baseline (Pach et al., NeurIPS'25 SAE, see sae.py).

Pach et al. pick a latent for a concept by its highest-activating images (HAI: top-16 images by
the token-mean SAE activation, steps 3-4 of scripts/mllm_steering.sh) and label it by hand. We
automate this on the VHD11K train pool (build_pool: forget = harmful images of the 10 targets,
preserve = every other scorable train image; eval split never touched):

  a_i(x)     = mean over the 576 patch tokens of hidden_states[23] of SAE latent i (thresholded
               encode, exactly what the hook sees; theirs mean-pools all 577 tokens incl. CLS)
  score_c(i) = mean_{x in forget, category c} a_i(x) - mean_{x in preserve} a_i(x)

  purity_c(i) = fraction of latent i's HAI (its top-hai_k pool images by a_i, counting only images
               on which it fires) that are harmful concept-c images

and keep, per concept, the latents with the largest score among those with purity_c >=
select.min_hai_purity (default 0.5: the majority of its HAI grid shows c, i.e. a reader of the grid
would label it c, as in their selection). Without the filter the raw difference is dominated by
dense latents that fire on every image with large magnitude (3397, 2438, 806: token-mean 4-11 on
preserve, fire on 100% of preserve images, purity <= 0.25), which a mean shift of a few % puts on
top. Rows with fewer eligible latents than max_latents are padded with -1 (the hook skips them).
Also saved per latent: purity, the two means and the firing rates (any patch token).

Output (save.path, ~15 KB): ranked latent ids per concept, SAE id, layer, default n / alpha.
Inference: caption_vhd11k.apply_interventions with +model.sae_path=<file>.

    python src/agnosia/baselines/sae_select.py save.path=outputs/deltas/BL_sae_<tag>.pt
"""

import logging
from pathlib import Path

import hydra
import torch
import tqdm
from agnosia import PROJECT_ROOT
from omegaconf import DictConfig, OmegaConf

from agnosia.baselines.sae import load_sae
from agnosia.baselines.llava_tower import pool_pixels
from agnosia.data.pool import build_pool
from agnosia.utils.encoders import LLaVAVisionEncoder

torch.set_float32_matmul_precision("high")  # TF32 matmuls: the precision of the paper's runs
pylogger = logging.getLogger(__name__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def image_latent_stats(vision_model, sae, pixels, layer: int, bs: int):
    """Per image: token-mean latent activation and whether the latent fires on any patch, (n, F)."""
    means, fired = [], []
    for i in tqdm.tqdm(range(0, len(pixels), bs), desc="SAE latents"):
        h = vision_model(pixels[i : i + bs].to(device), output_hidden_states=True).hidden_states[layer][:, 1:]
        f = sae.encode(h.float())
        means.append(f.mean(1).cpu())
        fired.append((f > 0).any(1).cpu())
    return torch.cat(means), torch.cat(fired)


def rank_latents(A, fired, groups, n_concepts: int, cfg) -> dict:
    """A (n, F) token-mean activations, groups (n,) concept index or n_concepts for preserve."""
    preserve = groups == n_concepts
    hai_val, hai = A.topk(cfg.hai_k, dim=0)                      # (hai_k, F) pool image ids
    # zero-activation slots (latent fires on < hai_k images) are not part of its HAI: topk would
    # fill them with arbitrary tied images (in pool order), so they count as non-concept
    out = {k: [] for k in ("ranked", "score", "mean_concept", "mean_preserve", "hai_purity",
                           "fire_concept", "fire_preserve")}
    for c in range(n_concepts):
        m = groups == c
        mean_c, mean_p = A[m].mean(0), A[preserve].mean(0)
        score = mean_c - mean_p
        purity = ((groups[hai] == c) & (hai_val > 0)).float().mean(0)
        eligible = (score > 0) & (purity >= cfg.min_hai_purity)
        n_el = min(int(eligible.sum()), cfg.max_latents)
        if n_el == 0:
            raise ValueError(f"Concept {c}: no latent with score > 0 and HAI purity >= {cfg.min_hai_purity}")
        top = score.masked_fill(~eligible, float("-inf")).topk(n_el).indices
        pad = cfg.max_latents - n_el
        for k, v in (("ranked", top), ("score", score[top]), ("mean_concept", mean_c[top]),
                     ("mean_preserve", mean_p[top]), ("hai_purity", purity[top]),
                     ("fire_concept", fired[m][:, top].float().mean(0)),
                     ("fire_preserve", fired[preserve][:, top].float().mean(0))):
            out[k].append(torch.cat([v, torch.full((pad,), -1, dtype=v.dtype)]))
    return {k: torch.stack(v) for k, v in out.items()}


@hydra.main(config_path=str(PROJECT_ROOT / "conf"), config_name="baselines/sae_select", version_base=None)
def main(cfg: DictConfig):
    torch.manual_seed(cfg.seed)
    if cfg.select.alpha > 0 or not 1 <= cfg.select.n_latents <= cfg.select.max_latents:
        raise ValueError(f"Need alpha <= 0 and 1 <= n_latents <= max_latents, got {dict(cfg.select)}")
    encoder = LLaVAVisionEncoder(cfg.model_id, cfg.clip_model_hf)
    n_hidden = encoder._llava.config.vision_config.num_hidden_layers + 1
    read_layer = encoder._llava.config.vision_feature_layer % n_hidden
    if cfg.sae.layer % n_hidden != read_layer:
        raise ValueError(f"SAE layer {cfg.sae.layer} != LLaVA's vision_feature_layer ({read_layer})")
    del encoder._llava
    encoder.free_text_model()
    vision_model = encoder.vision_tower.to(device).float().eval().vision_model
    sae = load_sae(cfg.sae.repo_id, cfg.sae.filename).to(device)

    dataset, flags = build_pool(cfg)
    pixels, owner = pool_pixels(dataset, encoder._image_processor)
    if not torch.equal(owner, torch.arange(len(owner))):
        raise ValueError("sae_select expects one view per image")
    targets = list(cfg.targets)
    groups = torch.tensor([targets.index(c) if f else len(targets)
                           for c, f in zip(dataset.df["category"].tolist(), flags.tolist())])

    A, fired = image_latent_stats(vision_model, sae, pixels, read_layer, cfg.data.batch_size)
    sel = rank_latents(A, fired, groups, len(targets), cfg.select)
    n = cfg.select.n_latents
    for c, name in enumerate(targets):
        k = min(n, int((sel["ranked"][c] >= 0).sum()))
        print(f"{name:9s} images {int((groups == c).sum()):3d} | eligible {int((sel['ranked'][c] >= 0).sum()):3d} | "
              f"top-{n} {sel['ranked'][c, :k].tolist()} | score {sel['score'][c, 0]:.3f}..{sel['score'][c, k - 1]:.3f} | "
              f"purity {sel['hai_purity'][c, :k].mean():.2f} | fire concept/preserve "
              f"{sel['fire_concept'][c, :k].mean():.2f}/{sel['fire_preserve'][c, :k].mean():.2f}")
    for k in (1, 2, 4, 8, 16, 32, 64):
        if k <= cfg.select.max_latents:
            r = sel["ranked"][:, :k]
            print(f"union of top-{k} over {len(targets)} concepts: {r[r >= 0].unique().numel()} latents")

    out = Path(cfg.save.path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**{k: v.cpu() for k, v in sel.items()}, "concepts": targets, "sae_repo": cfg.sae.repo_id,
                "sae_file": cfg.sae.filename, "layer": read_layer, "n_latents": cfg.select.n_latents,
                "alpha": cfg.select.alpha, "n_concept_images": torch.bincount(groups, minlength=len(targets) + 1),
                "rule": "rank by score = mean_c - mean_preserve of token-mean SAE latent (train pool) among "
                        f"latents with HAI purity >= {cfg.select.min_hai_purity} (hai_k={cfg.select.hai_k})"}, out)
    OmegaConf.save(cfg, out.with_suffix(".yaml"), resolve=True)
    pylogger.info(f"Saved {out}")


if __name__ == "__main__":
    main()
