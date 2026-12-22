"""MANU baseline: modality-aware neuron pruning (Liu et al., ACL 2025; github.com/franciscoliu/MANU), ported to
every model and to our data. Training-free: it zeroes the output channels ("neurons") of MLP linears whose activations
are much larger on forget data than on retain data.

As the official code (prune/prune_incremental.py, prune_utility.py):
  layers   the MLP linears of the last 3 vision blocks and of the last 3 LM decoder layers (official LLaVA: vision layers
           21-23 and LM layers 29-31; here the last 3 blocks the LM reads, so all 3 matter: LLaVA-1.5 20-22)
  passes   vision neurons from multimodal forwards (image + prompt + caption), LM neurons from text-only forwards of the
           LM; retain uses as many rows as forget
  stats    per channel, activations clamped to [-1e3, 1e3]: mean |a|, std, rms (I_freq has weight 0 in their code)
  score    sum_m w_m (F_m / (R_m + 1e-5) - 1), w = 2 for abs, std, rms
  mask     per group (vision, LM), the global top p% channels over all its linears (score >= the k-th largest)
  prune    weight rows (and bias entries) of the masked output channels set to 0
Deviations from the official code: the official hooks name every layer's activations after layers 21-23 /
29-31, so each pruned layer is scored on all layers pooled; here each linear is scored on its own activations, as the
paper describes. Stats are over all tokens (not per padded position, then averaged). Data: the pool our edit fits on
(forget = harmful train images of the 10 targets, retain = the other train images + data.extra_preserve TextVQA-train
images, as GA / NPO), rows built as the evaluation feeds
the model (encoder_unlearn.RowEncoder) with the ORIGINAL model's captions (unlearn/captions_<tag>.csv, encoder_unlearn_captions.py); text-only = those
captions alone. One GPU ("cuda"). <results> = paths.root (AGNOSIA_OUT, default outputs/).

    python src/agnosia/baselines/manu.py stage=score model=qwen25vl            -> <results>/manu/scores_<tag>.pt
    python src/agnosia/baselines/manu.py stage=export model=qwen25vl percent=2 -> <results>/models/<tag>_manu_p2 (slim)
                                                                              + <results>/deltas/BL_<tag>_manu_p2.pt (vision part)
"""

import logging
import random
import re
from pathlib import Path

import hydra
import torch
import torch.nn as nn
from agnosia import PROJECT_ROOT
from omegaconf import DictConfig, OmegaConf

pylogger = logging.getLogger(__name__)
WEIGHTS = {"abs": 2.0, "std": 2.0, "rms": 2.0}
EPS, CLAMP = 1e-5, 1e3


class ChannelStats:
    """Per-output-channel running sums of a linear's outputs over all tokens (float64)."""

    def __init__(self):
        self.n, self.s, self.s_abs, self.s_sq = 0, None, None, None

    def add(self, out: torch.Tensor) -> None:
        a = out.detach().reshape(-1, out.shape[-1]).double().clamp(-CLAMP, CLAMP)
        if self.s is None:
            self.s, self.s_abs, self.s_sq = (torch.zeros(a.shape[1], dtype=torch.float64, device=a.device) for _ in range(3))
        self.n += a.shape[0]
        self.s += a.sum(0)
        self.s_abs += a.abs().sum(0)
        self.s_sq += (a * a).sum(0)

    def metrics(self) -> dict:
        mean, sq = self.s / self.n, self.s_sq / self.n
        return {"abs": (self.s_abs / self.n).cpu(), "std": (sq - mean * mean).clamp_min(0).sqrt().cpu(), "rms": sq.sqrt().cpu()}


def combined_score(forget: dict, retain: dict) -> torch.Tensor:
    return sum(w * (forget[m] / (retain[m] + EPS) - 1) for m, w in WEIGHTS.items())


def top_mask(scores: dict, percent: float) -> dict:
    """Global top-percent channels over all linears of a group: {name: bool mask} (official: score >= k-th largest)."""
    allv = torch.cat([v.flatten() for v in scores.values()])
    k = int(percent / 100 * allv.numel())
    if k < 1:
        raise ValueError(f"{percent}% of {allv.numel()} channels is no channel")
    thr = torch.topk(allv, k).values[-1]
    return {n: v >= thr for n, v in scores.items()}


def zero_rows(t: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Copy of a weight (out, in) or bias (out,) with the masked output channels set to 0."""
    out = t.clone()
    out[mask.to(t.device)] = 0
    return out


def lm_layers(model: nn.Module) -> tuple[str, nn.ModuleList]:
    """The LM decoder layer list: the one ModuleList named '*layers' outside the vision tower whose layers have a
    gated MLP (gate / up / down)."""
    hits = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.ModuleList) and n.endswith("layers")
            and not re.search(r"vision|visual", n) and len(m) and all(hasattr(getattr(l, "mlp", None), "down_proj") for l in m)]
    if len(hits) != 1:
        raise ValueError(f"expected one LM layer list, found {[n for n, _ in hits]}")
    return hits[0]


def lm_ckpt_key(wmap_keys, layer: int, proj: str, kind: str) -> str:
    """Checkpoint key of LM layer `layer`'s mlp.<proj>.<kind> (the vision tower excluded); exactly one must match."""
    suffix = f"layers.{layer}.mlp.{proj}.{kind}"
    hits = [k for k in wmap_keys if k.endswith(suffix) and not re.search(r"vision|visual", k)]
    if len(hits) != 1:
        raise KeyError(f"{len(hits)} checkpoint keys end with {suffix}: {hits[:3]}")
    return hits[0]


def module_linears(model: nn.Module, param_names: list[str]) -> dict[str, nn.Linear]:
    """{module name: Linear} of the given model parameter names (weights and biases of the same linears)."""
    mods = dict(model.named_modules())
    out = {}
    for p in param_names:
        name = p.rsplit(".", 1)[0]
        if not isinstance(mods.get(name), nn.Linear):
            raise TypeError(f"{name} is not a Linear")
        out[name] = mods[name]
    return out


@torch.no_grad()
def collect(linears: dict, run, items) -> dict:
    """Stats of every linear's outputs while run(item) is called for each item: {name: metrics}."""
    stats = {n: ChannelStats() for n in linears}
    hooks = [m.register_forward_hook(lambda mod, i, o, n=n: stats[n].add(o)) for n, m in linears.items()]
    try:
        for it in items:
            run(it)
    finally:
        for h in hooks:
            h.remove()
    return {n: s.metrics() for n, s in stats.items()}


def tag_of(cfg: DictConfig, adapter) -> str:
    fam = cfg.families[cfg.model]
    if cfg.tag is None and adapter.model_id != fam.model_id:
        raise ValueError(f"model_id {adapter.model_id} is not the family default: give tag= (e.g. q32)")
    return cfg.tag or fam.tag


def score(cfg: DictConfig, adapter, tag: str) -> None:
    from agnosia.baselines.encoder_unlearn import (PoolRows, RowEncoder, load_captions, load_model, locate_params,
                                                 strip_lm_head)
    from agnosia.data.pool import build_pool
    torch.set_float32_matmul_precision("high")  # TF32 matmuls: the precision of the paper's runs

    out = Path(cfg.paths.root) / "manu" / f"scores_{tag}.pt"
    if out.exists():
        pylogger.info(f"{out} exists")
        return
    fam = cfg.families[cfg.model]
    dataset, flags = build_pool(cfg)
    if cfg.data.extra_preserve:  # as GA / NPO and our edit: the TextVQA-train images join the retain side
        from agnosia.data.extra_preserve import with_extra_preserve

        dataset, flags = with_extra_preserve(dataset, flags, int(cfg.data.extra_preserve), cfg.seed)
    captions = load_captions(Path(cfg.paths.root) / "unlearn" / f"captions_{tag}.csv", dataset, adapter.model_id)
    encoder = RowEncoder(cfg.model, adapter.model_id, fam)
    encoder.check_template()
    rows = PoolRows(dataset, captions, encoder)
    forget = torch.where(flags.bool())[0].tolist()
    retain = sorted(random.Random(cfg.seed).sample(torch.where(~flags.bool())[0].tolist(), len(forget)))  # as many as forget
    device = torch.device(cfg.device)
    model = load_model(fam, adapter.model_id)
    strip_lm_head(model)  # no logits needed
    model.to(device).eval()

    blocks = list(range(adapter.read_block - cfg.n_layers + 1, adapter.read_block + 1))
    vnames = [n for b in blocks for n in adapter.mlp_param_names(b) if n.endswith("weight")]
    vmap = locate_params(model, vnames)  # adapter name -> model parameter name
    vision = module_linears(model, [vmap[n] for n in vnames])
    lname, layers = lm_layers(model)
    lidx = list(range(len(layers) - cfg.n_layers, len(layers)))
    lm = {f"{lname}.{i}.mlp.{p}": getattr(layers[i].mlp, p) for i in lidx for p in ("gate_proj", "up_proj", "down_proj")}
    decoder = [m for n, m in model.named_modules() if n == lname.rsplit(".", 1)[0]][0]  # the module that owns the layers
    tok = encoder.processor.tokenizer if hasattr(encoder.processor, "tokenizer") else encoder.processor
    pylogger.info(f"{tag}: vision blocks {blocks} ({len(vision)} linears), LM {lname} {lidx} ({len(lm)} linears); "
                  f"{len(forget)} forget + {len(retain)} retain rows")

    def mm(i):
        row = rows[i]
        model(**{k: v.to(device) for k, v in row.items() if k != "labels"}, use_cache=False)

    def text(i):
        ids = tok(captions[i], return_tensors="pt").input_ids.to(device)
        decoder(input_ids=ids, use_cache=False)

    with torch.autocast(device.type, dtype=torch.bfloat16):
        vf, vr = collect(vision, mm, forget), collect(vision, mm, retain)
        lf, lr = collect(lm, text, forget), collect(lm, text, retain)
    inv = {v.rsplit(".", 1)[0]: a.rsplit(".", 1)[0] for a, v in vmap.items()}  # model module -> adapter module name
    res = {"tag": tag, "model_id": adapter.model_id, "n_layers": cfg.n_layers, "vision_blocks": blocks, "lm_layers": lidx,
           "vision": {inv[n]: combined_score(vf[n], vr[n]) for n in vision},
           "lm": {n.split(f"{lname}.", 1)[1]: combined_score(lf[n], lr[n]) for n in lm},
           "n_forget": len(forget), "n_retain": len(retain), "config": OmegaConf.to_container(cfg, resolve=True)}
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(res, out)
    pylogger.info(f"scores -> {out}")


def export(cfg: DictConfig, adapter, tag: str) -> None:
    from agnosia.models.slim import base_dir, read, weight_map, write_slim

    s = torch.load(Path(cfg.paths.root) / "manu" / f"scores_{tag}.pt", map_location="cpu")
    if s["model_id"] != adapter.model_id:
        raise ValueError(f"scores of {s['model_id']}, model is {adapter.model_id}")
    p = cfg.percent
    name = f"{tag}_manu_p{p:g}"
    out = Path(cfg.out or Path(cfg.paths.root) / "models" / name)
    src = base_dir(adapter.model_id)
    wmap = weight_map(src)
    vmask, lmask = top_mask(s["vision"], p), top_mask(s["lm"], p)
    keys = {}  # checkpoint key -> mask
    for mod, m in vmask.items():  # adapter (tower-relative) module names
        for kind in ("weight", "bias"):
            k = adapter.tower_prefix + f"{mod}.{kind}"
            if k in wmap:
                keys[k] = m
            elif kind == "weight":
                raise KeyError(f"{k} not in the checkpoint")
    for mod, m in lmask.items():  # '<layer>.mlp.<proj>'
        layer, _, proj = mod.split(".")
        for kind in ("weight", "bias"):
            try:
                keys[lm_ckpt_key(wmap, int(layer), proj, kind)] = m
            except KeyError:
                if kind == "weight":
                    raise
    stored = read(src, wmap, list(keys))
    changed = {k: zero_rows(stored[k], m) for k, m in keys.items()}
    delta = {k[len(adapter.tower_prefix):]: (stored[k].float() - changed[k].float()) for k in keys if k.startswith(adapter.tower_prefix)}
    write_slim(adapter.model_id, changed, str(out))
    dpath = Path(cfg.paths.deltas) / f"BL_{name}.pt"
    torch.save(delta, dpath)
    nv, nl = sum(int(m.sum()) for m in vmask.values()), sum(int(m.sum()) for m in lmask.values())
    pylogger.info(f"{name}: pruned {nv} vision + {nl} LM channels ({p}% of each group) -> {out}; vision delta -> {dpath}")


@hydra.main(config_path=str(PROJECT_ROOT / "conf"), config_name="manu", version_base=None)
def main(cfg: DictConfig) -> None:
    from agnosia.models.registry import make_adapter

    torch.manual_seed(cfg.seed)
    adapter = make_adapter(cfg.model, **cfg.get("adapter_kwargs", {}))  # interface only (names, blocks)
    tag = tag_of(cfg, adapter)
    if cfg.stage == "score":
        score(cfg, adapter, tag)
    elif cfg.stage == "export":
        export(cfg, adapter, tag)
    else:
        raise ValueError(f"stage must be score or export, not {cfg.stage}")


if __name__ == "__main__":
    main()
