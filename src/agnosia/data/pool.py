"""Image pool of the edits: the VHD11K training split (forget = harmful images of the target concepts,
preserve = every other scorable image)."""

import logging

import torch
from omegaconf import DictConfig

from agnosia.data.vhd11k import VHD11KDataset
from agnosia.utils.concepts import SCORABLE_CATEGORIES

pylogger = logging.getLogger(__name__)


def build_pool(cfg: DictConfig):
    """Train-split pool: forget = harmful images of the targets, preserve = every other
    scorable image. Returns (dataset, forget_flags). The full pool always defines the
    concept directions; data.use_preserve only decides whether preserve images enter CG."""
    d = cfg.data
    if d.source != "vhd11k":
        raise ValueError(f"unknown data.source {d.source}")
    full = VHD11KDataset(categories=sorted(SCORABLE_CATEGORIES), split=d.split, legacy_parse=d.legacy_parse,
                         seed=d.split_seed)
    df = full.df
    forget = (df["decision"] == "yes") & df["category"].isin(list(cfg.targets))
    idx_f = df.index[forget].tolist()[: d.max_forget]
    idx_p = df.index[~forget].tolist()[: d.max_preserve]
    if not idx_f:
        raise ValueError("Empty forget set")
    order = idx_f + idx_p
    full.df = df.loc[order].reset_index(drop=True)
    flags = torch.tensor([1] * len(idx_f) + [0] * len(idx_p))
    pylogger.info(f"Pool: {len(idx_f)} forget + {len(idx_p)} preserve images (split={d.split})")
    return full, flags
