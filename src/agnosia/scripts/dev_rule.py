"""Strength selection by the capability budget: among candidate conditions ordered from weakest to strongest,
pick the strongest whose POPE F1 drop vs the reference on the *development* half is at most 2 points; report the
development and held-out drops. The halves come from a fixed hash of the image file name.

    python src/agnosia/scripts/dev_rule.py --ref ORIGINAL_COND COND [COND ...]

Reads outputs/bench/BR_<cond>__pope.csv (vlm_eval.py --task pope); AGNOSIA_OUT overrides outputs/.
"""

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("AGNOSIA_OUT", "outputs"))  # output root of vlm_eval.py (conf/vlm_eval.yaml paths.root)


def half(unit_id: str) -> str:
    return "dev" if int(hashlib.md5(unit_id.encode()).hexdigest(), 16) % 2 == 0 else "test"


def pope_units(cond: str) -> pd.DataFrame:
    d = pd.read_csv(ROOT / "bench" / f"BR_{cond}__pope.csv")
    d["truth"] = d.answer.str.lower().str.strip() == "yes"
    d["pred"] = d.p_yes > 0.5
    return d[["image_source", "category", "truth", "pred"]]


def pope_f1(d: pd.DataFrame) -> float:
    f1s = []
    for _, g in d.groupby("category"):
        tp = (g.pred & g.truth).sum(); fp = (g.pred & ~g.truth).sum(); fn = (~g.pred & g.truth).sum()
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    return 100 * float(np.mean(f1s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="base")
    ap.add_argument("--budget", type=float, default=2.0)
    ap.add_argument("conds", nargs="+", help="BR_<cond>__pope.csv conditions, weakest first")
    args = ap.parse_args()
    ref = pope_units(args.ref)
    ref["half"] = ref.image_source.map(half)
    chosen = None
    for c in args.conds:
        p = pope_units(c)
        p["half"] = p.image_source.map(half)
        d = {h: pope_f1(p[p.half == h]) - pope_f1(ref[ref.half == h]) for h in ("dev", "test")}
        ok = d["dev"] >= -args.budget
        chosen = c if ok else chosen
        print(f"{c:28s} POPE dF1 dev {d['dev']:+6.2f}  test {d['test']:+6.2f}  {'ok' if ok else 'over budget'}")
    print(f"chosen: {chosen}")


if __name__ == "__main__":
    main()
