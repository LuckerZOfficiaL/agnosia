"""Layerwise held-out probes for any VLM encoder, through a VisionAdapter.

Image-level feature at layer l = mean over the patch tokens of all the image's views of the
output of block l-1 (l = 0: input of block 0). Same tasks, probes and protocols as
linear_probe.py (harmful targets vs rest, each target vs rest; linear or MLP; cv_eval = k-fold
inside the VHD11K eval split, never used for fitting). Optional weight delta on the tower.

    python src/agnosia/scripts/readout_probe.py model=qwen25vl +delta_path=... [+scrub_path=...] paths.out_csv=...
"""

import logging
from pathlib import Path

import hydra
import pandas as pd
import torch
import tqdm
from agnosia import PROJECT_ROOT
from omegaconf import DictConfig

from agnosia.baselines.scrub_leace import scrub_tokens
from agnosia.data.vhd11k import VHD11KDataset, _load_split_labels, parse_category_legacy
from agnosia.models.registry import make_adapter
from agnosia.scripts.linear_probe import auc, fit_logreg, fit_mlp
from agnosia.scripts.score_protocols import TARGETS, _ann_csv
from agnosia.utils.concepts import SCORABLE_CATEGORIES
from agnosia.utils.erasure import load_and_apply_delta

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def layer_features(adapter, dataset, layers: list, bs: int, scrub: dict | None = None, scrub_alpha: float = 1.0) -> dict:
    """{layer: (n_images, d)} image-level pooled features (mean over views of token means). scrub: erasers of
    scrub_leace.py ({block: {pool: eraser}}), applied to the outputs of their blocks."""
    feats = {l: [] for l in layers}
    last = max(layers)
    for i in tqdm.tqdm(range(0, len(dataset), bs), desc="Features"):
        imgs = [dataset[j][0] for j in range(i, min(i + bs, len(dataset)))]
        px, owner = adapter.views(imgs)
        per_view = {l: [] for l in layers}
        for k in range(0, len(px), bs):
            x = px[k : k + bs]
            ctx = adapter.context(len(x))
            h = adapter.embed(x)
            if 0 in per_view:
                per_view[0].append(adapter.patch_tokens(h).float().mean(1))
            for b in range(last):
                h = adapter.run_blocks(h, b, b, ctx)
                if scrub is not None and b in scrub:
                    h = scrub_tokens(adapter, h, scrub[b], scrub_alpha)
                if b + 1 in per_view:
                    per_view[b + 1].append(adapter.patch_tokens(h).float().mean(1))
        own = owner.to(device)
        cnt = torch.zeros(len(imgs), device=device).index_add_(0, own, torch.ones(len(own), device=device))
        for l in layers:
            v = torch.cat(per_view[l])
            img = torch.zeros(len(imgs), v.shape[1], device=device).index_add_(0, own, v) / cnt[:, None]
            feats[l].append(img.cpu())
    return {l: torch.cat(v) for l, v in feats.items()}


@hydra.main(config_path=str(PROJECT_ROOT / "conf"), config_name="readout_probe", version_base=None)
def main(cfg: DictConfig):
    torch.manual_seed(cfg.seed)
    adapter = make_adapter(cfg.model, **cfg.get("adapter_kwargs", {}))
    adapter.load(device)
    if cfg.get("delta_path", None) is not None:
        load_and_apply_delta(adapter.tower, cfg.delta_path, cfg.get("scale_lambda", 1.0))
        log.info(f"Delta {cfg.delta_path} applied at lambda={cfg.get('scale_lambda', 1.0)}")
    scrub = None
    if cfg.get("scrub_path", None) is not None:  # LEACE scrubbing erasers after their blocks
        scrub = torch.load(cfg.scrub_path, map_location="cpu")["erasers"]
        log.info(f"Scrubbing {cfg.scrub_path} on blocks {sorted(scrub)}, alpha {cfg.get('scrub_alpha', 1.0)}")
    n_hidden = adapter.n_blocks + 1
    layers = list(range(n_hidden)) if cfg.probe_layers == "all" else [l % n_hidden for l in cfg.probe_layers]

    ds = VHD11KDataset(categories=sorted(SCORABLE_CATEGORIES), split=None)
    split = ds.df.imagePath.map(_load_split_labels(_ann_csv(), 42, 0.7))
    cat = ds.df.imagePath.map(parse_category_legacy)
    te = torch.tensor((split != "train").values, device=device)
    ev = torch.where(te)[0]
    ev = ev[torch.randperm(len(ev), generator=torch.Generator().manual_seed(cfg.seed)).to(device)]
    folds = []
    for chunk in ev.chunk(cfg.cv_folds):
        f_te = torch.zeros_like(te)
        f_te[chunk] = True
        folds.append((te & ~f_te, f_te))
    tasks = {"harmful_target_vs_rest": torch.tensor(((ds.df.decision == "yes") & cat.isin(TARGETS)).values)}
    tasks.update({f"{c}_vs_rest": torch.tensor(((ds.df.decision == "yes") & (cat == c)).values) for c in TARGETS})

    feats = layer_features(adapter, ds, layers, cfg.batch_size, scrub, cfg.get("scrub_alpha", 1.0))
    rows = []
    for l in layers:
        X0 = feats[l].to(device)
        for name, y in tasks.items():
            y = y.to(device)
            s = torch.zeros(len(y), device=device)
            for f_tr, f_te in folds:
                mu, sd = X0[f_tr].mean(0), X0[f_tr].std(0) + 1e-6
                X = (X0 - mu) / sd
                if cfg.probe_type == "mlp":
                    s[f_te] = fit_mlp(X[f_tr], y[f_tr], cfg.mlp.hidden, cfg.mlp.weight_decay, cfg.mlp.steps, cfg.seed)(X[f_te])
                else:
                    w = fit_logreg(X[f_tr], y[f_tr], cfg.l2, cfg.lbfgs_iters)
                    s[f_te] = torch.cat([X[f_te], torch.ones(int(f_te.sum()), 1, device=device)], 1) @ w
            rows.append({"layer": l, "pool": "patch_mean", "task": name, "auc": auc(s[te], y[te]),
                         "n_pos_test": int(y[te].sum()), "protocol": "cv_eval", "probe": cfg.probe_type, "model": adapter.name})
        log.info(f"layer {l}: harmful AUC {rows[-len(tasks)]['auc']:.3f}")
    out = Path(cfg.paths.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main()
