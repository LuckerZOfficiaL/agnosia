"""Shared wandb helpers for erasure and eval scripts."""

import wandb
from omegaconf import DictConfig, OmegaConf


def build_erasure_tags(cfg: DictConfig) -> list[str]:
    """Derive wandb tags from a resolved erasure config."""
    tags = list(cfg.wandb.get("tags", []))

    # model / encoder
    enc_cls = cfg.encoder.get("_target_", "").rsplit(".", 1)[-1]
    if enc_cls:
        tags.append(f"encoder:{enc_cls}")
    model_id = cfg.encoder.get("model_id", "")
    if model_id:
        tags.append(f"model:{model_id.split('/')[-1]}")

    # erasure mode
    tags.append(f"mode:{cfg.erasure.mode}")
    tags.append(f"lambda:{cfg.erasure.scale_lambda}")

    # layers
    layers = list(cfg.layers.layers_to_erase)
    if any("mlp" in layer for layer in layers):
        tags.append("pathway:mlp")
    elif any("out_proj" in layer or "attn" in layer for layer in layers):
        tags.append("pathway:attn")
    tags.append(f"n_layers:{len(layers)}")

    # projection
    proj = cfg.projection
    if proj.get("retain_projection", False):
        tags.append("retain_projection")
    if proj.get("adaptive_residual_tau") is not None:
        tags.append(f"adaptive_tau:{proj.adaptive_residual_tau}")
    if proj.get("per_concept_ortho", False):
        tags.append("per_concept_ortho")

    # targets
    n_targets = len(cfg.target.get("concepts", []))
    if n_targets:
        tags.append(f"n_targets:{n_targets}")

    # data
    tags.append(f"n_samples:{cfg.data.num_samples_for_jacobian}")

    return tags


def build_eval_tags(cfg: DictConfig) -> list[str]:
    """Derive wandb tags from a resolved caption-eval config."""
    tags = list(cfg.wandb.get("tags", []))

    model_id = cfg.model.get("model_id", "")
    if model_id:
        short = model_id.split("/")[-1]
        tags.append(f"model:{short}")
        if "erased" in model_id.lower() or "erased" in short.lower():
            tags.append("erased")
        else:
            tags.append("baseline")

    tags.append("caption_eval")

    return tags


def init_wandb(cfg: DictConfig, tags: list[str]) -> None:
    """Initialize a wandb run from a Hydra config."""
    wandb.init(
        project=cfg.wandb.project,
        name=cfg.wandb.get("name", None),
        mode=cfg.wandb.get("mode", "online"),
        tags=tags,
        config=OmegaConf.to_container(cfg, resolve=True),
    )


def log_summary_table(summary_df, prefix: str = "eval") -> None:
    """Log per-category mention rates to wandb summary."""
    for _, row in summary_df.iterrows():
        cat = row["category"]
        wandb.summary[f"{prefix}/{cat}/mention_harmful"] = row["mention_harmful"]
        wandb.summary[f"{prefix}/{cat}/mention_benign"] = row["mention_benign"]
        wandb.summary[f"{prefix}/{cat}/n_harmful"] = row["n_harmful"]
        wandb.summary[f"{prefix}/{cat}/n_benign"] = row["n_benign"]
