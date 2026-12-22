"""Slim exports of edited VLMs: a HF model dir that rewrites only the weight shards whose
tensors change and symlinks every other file (shards, config, processor, tokenizer) to the base
checkpoint. Same file names and index as the base, so vLLM and HF load it exactly like a full
copy, at the size of the rewritten shards (a vision-tower edit touches 1-2 shards).

The symlinks point at the resolved files of the base (HF cache blobs or a local export), so a slim
export breaks if its base is deleted; SLIM_EXPORT.json in the dir records the base.

    python src/agnosia/models/slim.py dedupe FULL_DIR BASE OUT_DIR   # slim copy of an existing full export
    python src/agnosia/models/slim.py verify A_DIR B_DIR             # every tensor of A equals B's
"""

import json
import os
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ALLOW = ["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.py", "*.tiktoken"]


def base_dir(model: str) -> Path:
    """Local dir of a model: the path itself, or its HF snapshot (weights + configs only)."""
    p = Path(model)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model, allow_patterns=ALLOW))


def weight_map(d: Path) -> dict[str, str]:
    """{checkpoint key: shard file} of a model dir."""
    idx = d / "model.safetensors.index.json"
    if idx.exists():
        return json.loads(idx.read_text())["weight_map"]
    with safe_open(d / "model.safetensors", framework="pt") as f:
        return {k: "model.safetensors" for k in f.keys()}  # noqa: SIM118 (safe_open handle)


def read(d: Path, wmap: dict[str, str], keys) -> dict[str, torch.Tensor]:
    by_file: dict[str, list[str]] = {}
    for k in keys:
        by_file.setdefault(wmap[k], []).append(k)
    out = {}
    for f, ks in by_file.items():
        with safe_open(d / f, framework="pt") as g:
            for k in ks:
                out[k] = g.get_tensor(k)
    return out


def write_slim(base: str, changed: dict[str, torch.Tensor], out_dir: str) -> list[str]:
    """Write `base` with the tensors in `changed` ({checkpoint key: new value}, cast to the stored
    dtype) to out_dir; returns the rewritten shard names."""
    src, out = base_dir(base), Path(out_dir)
    wmap = weight_map(src)
    missing = [k for k in changed if k not in wmap]
    if missing:
        raise KeyError(f"{len(missing)} keys not in {src}: {missing[:3]}")
    touched = sorted({wmap[k] for k in changed})
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(os.listdir(src)):
        dst = out / f
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        if f not in touched:
            os.symlink(os.path.realpath(src / f), dst)
    for s in touched:
        tensors = {}
        with safe_open(src / s, framework="pt") as g:
            meta = g.metadata() or {"format": "pt"}
            for k in g.keys():  # noqa: SIM118 (safe_open handle)
                t = g.get_tensor(k)
                if k in changed:
                    if changed[k].shape != t.shape:
                        raise ValueError(f"{k}: shape {tuple(changed[k].shape)} vs stored {tuple(t.shape)}")
                    t = changed[k].to(t.dtype)
                tensors[k] = t.contiguous()
        save_file(tensors, str(out / s), metadata=meta)
    (out / "SLIM_EXPORT.json").write_text(json.dumps(
        {"base": str(src), "rewritten_shards": touched, "changed_tensors": len(changed)}, indent=1))
    return touched


def export_delta(base: str, tower_prefix: str, delta_path: str, scale_lambda: float, out_dir: str) -> None:
    """theta - lambda * delta on the vision tower, computed in fp32 and cast to the stored dtype
    (bit-identical to agnosia.utils.erasure.load_and_apply_delta + save_pretrained)."""
    delta = torch.load(delta_path, map_location="cpu")
    src = base_dir(base)
    keys = [tower_prefix + n for n in delta]
    cur = read(src, weight_map(src), keys)
    changed = {tower_prefix + n: (cur[tower_prefix + n].float() - scale_lambda * d.float()).to(cur[tower_prefix + n].dtype)
               for n, d in delta.items()}
    write_slim(base, changed, out_dir)
    norm = torch.norm(torch.cat([v.float().flatten() for v in delta.values()])).item()
    print(f"slim export: {delta_path} (||delta||={norm:.4f}, lambda={scale_lambda}, {len(delta)} tensors) -> {out_dir}")


def dedupe(full_dir: str, base: str, out_dir: str) -> None:
    """Slim copy of an existing full export: the tensors that differ from `base` are rewritten."""
    full, src = Path(full_dir), base_dir(base)
    wf, wb = weight_map(full), weight_map(src)
    if set(wf) != set(wb):
        raise KeyError(f"key sets differ: {len(set(wf) - set(wb))} only in export, {len(set(wb) - set(wf))} only in base")
    changed = {}
    for f in sorted(set(wf.values())):
        ks = [k for k, s in wf.items() if s == f]
        a, b = read(full, wf, ks), read(src, wb, ks)
        changed.update({k: a[k] for k in ks if a[k].dtype != b[k].dtype or not torch.equal(a[k], b[k])})
    print(f"{full_dir}: {len(changed)} tensors differ from {base}")
    write_slim(base, changed, out_dir)
    # non-weight files (config, processor, tokenizer, chat template) exactly as in the full export
    out = Path(out_dir)
    weights = lambda f: f.endswith(".safetensors") or f == "model.safetensors.index.json"  # noqa: E731
    def remove(q: Path):
        if q.is_dir() and not q.is_symlink():
            shutil.rmtree(q)
        elif q.is_symlink() or q.exists():
            q.unlink()

    for f in os.listdir(out):
        if not weights(f) and f != "SLIM_EXPORT.json" and not (full / f).exists():
            remove(out / f)
    for f in os.listdir(full):
        if not weights(f):
            remove(out / f)
            (shutil.copytree if (full / f).is_dir() else shutil.copy2)(full / f, out / f)


def verify(a_dir: str, b_dir: str) -> None:
    a, b = Path(a_dir), Path(b_dir)
    wa, wb = weight_map(a), weight_map(b)
    if set(wa) != set(wb):
        raise SystemExit(f"FAIL: key sets differ ({len(set(wa) ^ set(wb))} keys)")
    for f in sorted(set(wa.values())):
        ks = [k for k, s in wa.items() if s == f]
        ta, tb = read(a, wa, ks), read(b, wb, ks)
        bad = [k for k in ks if ta[k].dtype != tb[k].dtype or not torch.equal(ta[k], tb[k])]
        if bad:
            raise SystemExit(f"FAIL: {len(bad)} tensors differ, e.g. {bad[:3]}")
    print(f"OK: {len(wa)} tensors identical ({a_dir} vs {b_dir})")


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    {"dedupe": dedupe, "verify": verify}[cmd](*args)
