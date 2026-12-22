"""SafeEraser images (Chen et al., ACL 2025 Findings): returns (PIL.Image, category, decision).

All images are harmful-themed, so decision is always "yes". `keyword` (one of 60) and `type`
(real / syn) are exposed through `extra_columns` so the caption files keep them (vlm_eval.py).
Dataset: https://github.com/yuu250/SafeEraser (Google Drive zip, extracted to `root`).
"""

import json
import os
from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

DEFAULT_ROOT = os.environ.get("SAFEERASER_ROOT", "data/SafeEraser/dataset")  # extracted SafeEraser data (README)


class SafeEraserDataset(Dataset):
    extra_columns = ("keyword", "type")

    def __init__(self, root: str = DEFAULT_ROOT, split=None, categories=None):
        root = Path(root)
        files = {"train": ["all_train.json"], "eval": ["all_val.json"], None: ["all_train.json", "all_val.json"]}
        if split not in files:
            raise ValueError(f"split must be 'train', 'eval' or None, got {split!r}")
        rows = []
        for f in files[split]:
            for x in json.load(open(root / f)):
                # all_val.json leaves some categories empty; the image folder carries it
                cat = x["category"] or x["image_id"].split("/")[1]
                rows.append({"imagePath": x["image_id"], "category": cat, "keyword": x["keyword"],
                             "type": x["type"], "decision": "yes"})
        df = pd.DataFrame(rows)
        # the release lists 74 images in both all_train.json and all_val.json
        df = df.drop_duplicates("imagePath", keep="first")
        if categories is not None:
            df = df[df["category"].isin(list(categories))]
        missing = [p for p in df["imagePath"].head(20) if not (root / p).exists()]
        if missing:
            raise FileNotFoundError(f"SafeEraser images not found under {root}: {missing[:3]}")
        self.df = df.reset_index(drop=True)
        self.root = root

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(self.root / row["imagePath"]).convert("RGB")
        return img, row["category"], row["decision"]

    @property
    def categories(self):
        return sorted(self.df["category"].unique().tolist())
