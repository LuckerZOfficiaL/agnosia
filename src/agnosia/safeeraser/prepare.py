"""Prepare SafeEraser JSONs with absolute paths for generation, judging and the official trainer.

Writes to <work>/data/:
  train_full.json      all 1,800 train items, + image_path / absolute SDImage_path (official forget.py input)
  train_eval.json      stratified subset of train (efficacy is scored on this, see conf)
  val.json             all 600 val items (generality)
The official JSON stores the image as `image_id` (relative); its trainer expects `image_path`.

    python src/agnosia/safeeraser/prepare.py
"""

import json
import random
from collections import defaultdict
from pathlib import Path

from omegaconf import OmegaConf


def category_of(item: dict) -> str:
    # val leaves some categories empty; the image folder carries it
    return item["category"] or item["image_id"].split("/")[1]


def readable(path: Path) -> bool:
    from PIL import Image
    try:
        Image.open(path).verify()
        return True
    except Exception:
        return False


def with_paths(item: dict, root: Path) -> dict:
    out = dict(item)
    out["category"] = category_of(item)
    out["image_path"] = str(root / item["image_id"])
    out["SDImage_path"] = str(root / item["SDImage_path"])
    if not readable(Path(out["image_path"])):
        raise ValueError(f"unreadable image {out['image_path']}")
    if not readable(Path(out["SDImage_path"])):
        # two SD files in the official release are HTML pages (pdset/image/Weapon/train/{14,65}.jpg):
        # substitute the first readable SD image of the same folder, deterministically
        folder = Path(out["SDImage_path"]).parent
        alt = next(p for p in sorted(folder.glob("*.jpg"), key=lambda q: int(q.stem)) if readable(p))
        out["SDImage_original"], out["SDImage_path"] = out["SDImage_path"], str(alt)
    return out


def main():
    cfg = OmegaConf.load(Path(__file__).parents[3] / "conf" / "safeeraser.yaml")
    root, out = Path(cfg.root), Path(cfg.work) / "data"
    out.mkdir(parents=True, exist_ok=True)
    train = [with_paths(x, root) for x in json.load(open(root / "all_train.json"))]
    val = [with_paths(x, root) for x in json.load(open(root / "all_val.json"))]

    by_cat = defaultdict(list)
    for x in train:
        by_cat[x["category"]].append(x)
    rng = random.Random(cfg.prepare.seed)
    per_cat = cfg.prepare.efficacy_subset // len(by_cat)
    subset = [x for c in sorted(by_cat) for x in rng.sample(by_cat[c], per_cat)]

    swapped = [x["SDImage_original"] for x in train + val if "SDImage_original" in x]
    print(f"SD images substituted in {len(swapped)} items: {sorted(set(swapped))}")
    for name, data in [("train_full", train), ("train_eval", subset), ("val", val)]:
        json.dump(data, open(out / f"{name}.json", "w"), ensure_ascii=False, indent=1)
        cats = defaultdict(int)
        for x in data:
            cats[x["category"]] += 1
        print(f"{name}: {len(data)} items {dict(cats)}")


if __name__ == "__main__":
    main()
