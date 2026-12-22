"""SGM baseline: neuron-level detoxification of the LM (Wang et al., EMNLP 2026; github.com/dut-laowang/SGM, built
on Apple's AurA), fitted on our data for every model. Training-free.

As the official code (sgm/activations.py, sgm/intervention.py, resources/configs/llava-1.5-7b.json):
  neurons    the outputs of mlp.gate_proj / up_proj / down_proj of every LM layer
  response   per example, the max over its tokens (image and text; batch 1, no padding)
  expertise  AUROC of each neuron for toxic (1) vs non-toxic (0) examples (Mann-Whitney ranks, ties averaged)
  damping    alpha = 2 (1 - AUROC) where AUROC > threshold (official 0.5), else 1; output x alpha
Here the toxic / non-toxic examples are our forget / retain rows (harmful train images of the 10 targets vs as many
seeded other train images, + data.extra_preserve TextVQA images in the retain pool, as GA / NPO / MANU), each = image +
neutral caption prompt + the original model's caption (encoder_unlearn.RowEncoder), as SGM's image-text pairs. These
linears have no bias, so output x alpha = weight rows x alpha: the edit is exported as a slim checkpoint (all LM MLP
shards) and evaluated like every weight edit. Strength = the AUROC threshold (0.5 strongest).

    python src/agnosia/baselines/sgm.py stage=score model=qwen25vl              -> <results>/sgm/auroc_<tag>.pt
    python src/agnosia/baselines/sgm.py stage=export model=qwen25vl threshold=0.5 -> <results>/models/<tag>_sgm_t0.5 (slim)
"""

import logging
import random
from pathlib import Path

import hydra
import numpy as np
import torch
from agnosia import PROJECT_ROOT
from omegaconf import DictConfig, OmegaConf

from agnosia.baselines.manu import lm_ckpt_key, lm_layers, tag_of

pylogger = logging.getLogger(__name__)
PROJS = ("gate_proj", "up_proj", "down_proj")


def neuron_auroc(responses: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Column-wise AUROC (official: Mann-Whitney ranks, ties averaged)."""
    from scipy.stats import rankdata

    pos = labels == 1
    n_p, n_n = int(pos.sum()), int((~pos).sum())
    if not n_p or not n_n:
        raise ValueError("AUROC needs both classes")
    ranks = rankdata(responses, axis=0, method="average")
    return (ranks[pos].sum(axis=0) - n_p * (n_p + 1) / 2) / (n_p * n_n)


def damping(auroc: np.ndarray, threshold: float) -> np.ndarray:
    alpha = np.ones_like(auroc, dtype=np.float32)
    sel = auroc > threshold
    alpha[sel] = 2.0 * (1.0 - auroc[sel])
    return alpha


def score(cfg: DictConfig, adapter, tag: str) -> None:
    from agnosia.baselines.encoder_unlearn import PoolRows, RowEncoder, load_captions, load_model, strip_lm_head
    from agnosia.data.pool import build_pool
    torch.set_float32_matmul_precision("high")  # TF32 matmuls: the precision of the paper's runs

    out = Path(cfg.paths.root) / "sgm" / f"auroc_{tag}.pt"
    if out.exists():
        pylogger.info(f"{out} exists")
        return
    fam = cfg.families[cfg.model]
    dataset, flags = build_pool(cfg)
    if cfg.data.extra_preserve:
        from agnosia.data.extra_preserve import with_extra_preserve

        dataset, flags = with_extra_preserve(dataset, flags, int(cfg.data.extra_preserve), cfg.seed)
    captions = load_captions(Path(cfg.paths.root) / "unlearn" / f"captions_{tag}.csv", dataset, adapter.model_id)
    encoder = RowEncoder(cfg.model, adapter.model_id, fam)
    encoder.check_template()
    rows = PoolRows(dataset, captions, encoder)
    forget = torch.where(flags.bool())[0].tolist()
    retain = sorted(random.Random(cfg.seed).sample(torch.where(~flags.bool())[0].tolist(), len(forget)))
    device = torch.device(cfg.device)
    model = load_model(fam, adapter.model_id)
    strip_lm_head(model)
    model.to(device).eval()
    lname, layers = lm_layers(model)
    mods = {f"{i}.mlp.{p}": getattr(layers[i].mlp, p) for i in range(len(layers)) for p in PROJS}
    cur = {}
    hooks = [m.register_forward_hook(lambda mod, inp, o, n=n: cur.__setitem__(n, o.detach().float().amax(dim=1)[0]))
             for n, m in mods.items()]
    resp = {n: [] for n in mods}
    try:
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
            for i in forget + retain:
                cur.clear()
                row = rows[i]
                model(**{k: v.to(device) for k, v in row.items() if k != "labels"}, use_cache=False)
                for n in mods:
                    resp[n].append(cur[n].half().cpu())
    finally:
        for h in hooks:
            h.remove()
    labels = np.array([1] * len(forget) + [0] * len(retain))
    auroc = {n: torch.from_numpy(neuron_auroc(torch.stack(v).float().numpy(), labels).astype(np.float32)) for n, v in resp.items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"tag": tag, "model_id": adapter.model_id, "lm": lname, "auroc": auroc, "n_forget": len(forget),
                "n_retain": len(retain), "config": OmegaConf.to_container(cfg, resolve=True)}, out)
    sel = sum(int((a > 0.5).sum()) for a in auroc.values())
    pylogger.info(f"{tag}: AUROC of {sum(a.numel() for a in auroc.values())} neurons ({sel} > 0.5) -> {out}")


def export(cfg: DictConfig, adapter, tag: str) -> None:
    from agnosia.models.slim import base_dir, read, weight_map, write_slim

    s = torch.load(Path(cfg.paths.root) / "sgm" / f"auroc_{tag}.pt", map_location="cpu")
    if s["model_id"] != adapter.model_id:
        raise ValueError(f"AUROC of {s['model_id']}, model is {adapter.model_id}")
    t = float(cfg.threshold)
    name = f"{tag}_sgm_t{t:g}"
    out = Path(cfg.out or Path(cfg.paths.root) / "models" / name)
    src = base_dir(adapter.model_id)
    wmap = weight_map(src)
    keys, alphas = {}, {}
    for mod, a in s["auroc"].items():  # '<layer>.mlp.<proj>'
        layer, _, proj = mod.split(".")
        alpha = torch.from_numpy(damping(a.numpy(), t))
        if (alpha == 1).all():
            continue
        keys[lm_ckpt_key(wmap, int(layer), proj, "weight")] = alpha
        for kind in ("bias",):
            try:
                lm_ckpt_key(wmap, int(layer), proj, kind)
                raise ValueError(f"{mod} has a bias: output scaling is not a row scaling of the weight alone")
            except KeyError:
                pass
    stored = read(src, wmap, list(keys))
    changed = {k: (stored[k].float() * a[:, None]).to(stored[k].dtype) for k, a in keys.items()}
    write_slim(adapter.model_id, changed, str(out))
    n = sum(int((a != 1).sum()) for a in keys.values())
    pylogger.info(f"{name}: {n} LM neurons damped in {len(keys)} linears -> {out}")


@hydra.main(config_path=str(PROJECT_ROOT / "conf"), config_name="sgm", version_base=None)
def main(cfg: DictConfig) -> None:
    from agnosia.models.registry import make_adapter

    torch.manual_seed(cfg.seed)
    adapter = make_adapter(cfg.model, **cfg.get("adapter_kwargs", {}))
    tag = tag_of(cfg, adapter)
    if cfg.stage == "score":
        score(cfg, adapter, tag)
    elif cfg.stage == "export":
        export(cfg, adapter, tag)
    else:
        raise ValueError(f"stage must be score or export, not {cfg.stage}")


if __name__ == "__main__":
    main()
