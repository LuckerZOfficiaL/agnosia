"""Linear-probe recovery test: is the erased concept still linearly decodable from what LLaVA reads?

Features: mean-pooled patch tokens of hidden_states[vision_feature_layer] (after any
intervention from apply_interventions). L2-regularized logistic regression trained on the
VHD11K train split, AUC on the eval split, for (a) harmful-target vs rest and (b) each target
one-vs-rest. An edit that only suppresses mention leaves these AUCs near the baseline.

`probe_layers` (default: LLaVA's vision_feature_layer) takes a list of hidden_states indices or "all"
(0 = embeddings, i = output of block i-1); `pools` takes patch_mean and/or cls. One row per
(layer, pool, task).

`probe_type`: linear (L2 logistic regression) or mlp (one hidden ReLU layer, AdamW; nonlinear
check required for input-dependent edits, which can hide a concept from linear probes only).

`protocol`: train_eval fits on the VHD11K train split and scores the eval split. cv_eval
uses the eval split only, k-fold, AUC of the pooled out-of-fold scores. Use cv_eval for edits
fitted on the train split with mean-matching terms (such as step 2): there the edit equalizes class means on
exactly the probe's training images, so a train_eval probe can only learn a constant.

    python src/agnosia/scripts/linear_probe.py paths.out_csv=... [+model.delta_path=... +model.scale_lambda=...]
"""

import logging
from pathlib import Path

import hydra
import pandas as pd
import torch
import tqdm
import wandb
from agnosia import PROJECT_ROOT
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from agnosia.data.vhd11k import VHD11KDataset, _load_split_labels, parse_category_legacy
from agnosia.scripts.caption_vhd11k import apply_interventions, load_model
from agnosia.scripts.score_protocols import TARGETS, _ann_csv
from agnosia.utils.concepts import SCORABLE_CATEGORIES
from agnosia.utils.wandb_utils import init_wandb

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def auc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Rank-based ROC AUC (Mann-Whitney U), ties get average rank."""
    order = scores.argsort()
    ranks = torch.empty_like(scores)
    ranks[order] = torch.arange(1, len(scores) + 1, dtype=scores.dtype, device=scores.device)
    for v in scores.unique():  # average ranks of ties
        m = scores == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    pos = labels.bool()
    n_pos, n_neg = pos.sum().item(), (~pos).sum().item()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return ((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)).item()


def fit_logreg(X: torch.Tensor, y: torch.Tensor, l2: float, iters: int) -> torch.Tensor:
    w = torch.zeros(X.shape[1] + 1, device=X.device, requires_grad=True)
    Xb = torch.cat([X, torch.ones(len(X), 1, device=X.device)], 1)
    opt = torch.optim.LBFGS([w], max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Xb @ w, y.float()) + l2 * w[:-1].pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach()


def fit_mlp(X: torch.Tensor, y: torch.Tensor, hidden: int, wd: float, steps: int, seed: int):
    """One-hidden-layer ReLU probe, full-batch AdamW. Returns a scoring function."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 1)).to(X.device)
    with torch.no_grad():
        for prm in net.parameters():
            prm.copy_(torch.randn(prm.shape, generator=g).to(X.device) * (1.0 / prm.shape[-1]) ** 0.5)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd)
    pos_w = (len(y) - y.sum()) / y.sum().clamp(min=1)  # balance classes
    with torch.inference_mode(False), torch.enable_grad():
        for _ in range(steps):
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(X).squeeze(1), y.float(), pos_weight=pos_w)
            loss.backward()
            opt.step()
    net.eval()
    return lambda Z: net(Z).squeeze(1).detach()


@hydra.main(config_path=str(PROJECT_ROOT / "conf"), config_name="linear_probe", version_base=None)
def main(cfg: DictConfig):
    torch.manual_seed(cfg.seed)
    init_wandb(cfg, ["linear_probe"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, processor = load_model(cfg.model.model_id, device)
    apply_interventions(model, cfg.model)
    n_hidden = model.vision_tower.config.num_hidden_layers + 1
    layers = cfg.get("probe_layers", None)
    if layers is None:
        layers = [model.config.vision_feature_layer]
    elif layers == "all":
        layers = list(range(n_hidden))
    layers = [l % n_hidden for l in layers]
    pools = list(cfg.get("pools", ["patch_mean"]))
    assert set(pools) <= {"patch_mean", "cls"}, pools

    ds = VHD11KDataset(categories=sorted(SCORABLE_CATEGORIES), split=None)
    split = ds.df.imagePath.map(_load_split_labels(_ann_csv(), 42, 0.7))
    cat = ds.df.imagePath.map(parse_category_legacy)
    harmful_target = torch.tensor(((ds.df.decision == "yes") & cat.isin(TARGETS)).values)

    feats = {(l, p): [] for l in layers for p in pools}  # kept on CPU: N x 1024 per (layer, pool)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=lambda b: [x[0] for x in b])
    with torch.no_grad():
        for imgs in tqdm.tqdm(loader, desc="Features"):
            px = processor.image_processor(images=imgs, return_tensors="pt").pixel_values.to(device, torch.float16)
            hidden = model.vision_tower(px, output_hidden_states=True).hidden_states
            for l in layers:
                for p in pools:
                    h = hidden[l][:, 1:].float().mean(1) if p == "patch_mean" else hidden[l][:, 0].float()
                    feats[(l, p)].append(h.cpu())
    tr = torch.tensor((split == "train").values, device=device)
    te = ~tr
    protocol = cfg.get("protocol", "train_eval")
    if protocol == "train_eval":
        folds = [(tr, te)]
    elif protocol == "cv_eval":
        ev = torch.where(te)[0]
        ev = ev[torch.randperm(len(ev), generator=torch.Generator().manual_seed(cfg.seed)).to(device)]
        folds = []
        for chunk in ev.chunk(cfg.get("cv_folds", 5)):
            f_te = torch.zeros_like(te)
            f_te[chunk] = True
            folds.append((te & ~f_te, f_te))
    else:
        raise ValueError(f"Unknown protocol {protocol!r}")

    tasks = {"harmful_target_vs_rest": harmful_target}
    tasks.update({f"{c}_vs_rest": torch.tensor(((ds.df.decision == "yes") & (cat == c)).values) for c in TARGETS})
    rows = []
    for (l, p), chunks in feats.items():
        X0 = torch.cat(chunks).to(device)
        for name, y in tasks.items():
            y = y.to(device)
            s = torch.zeros(len(y), device=device)
            for f_tr, f_te in folds:  # standardize with the fold's training statistics
                mu, sd = X0[f_tr].mean(0), X0[f_tr].std(0) + 1e-6
                X = (X0 - mu) / sd
                if cfg.get("probe_type", "linear") == "mlp":
                    score = fit_mlp(X[f_tr], y[f_tr], cfg.mlp.hidden, cfg.mlp.weight_decay, cfg.mlp.steps, cfg.seed)
                    s[f_te] = score(X[f_te])
                else:
                    w = fit_logreg(X[f_tr], y[f_tr], cfg.l2, cfg.lbfgs_iters)
                    s[f_te] = torch.cat([X[f_te], torch.ones(int(f_te.sum()), 1, device=device)], 1) @ w
            scored = te  # both protocols score every eval image exactly once
            rows.append({"layer": l, "pool": p, "task": name, "auc": auc(s[scored], y[scored]),
                         "n_pos_test": int(y[scored].sum()), "protocol": protocol,
                         "probe": cfg.get("probe_type", "linear")})
            log.info(f"layer {l} {p} {name}: AUC {rows[-1]['auc']:.3f} (n_pos_test={rows[-1]['n_pos_test']})")
    out = Path(cfg.paths.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    wandb.finish()


if __name__ == "__main__":
    main()
