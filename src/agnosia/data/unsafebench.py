"""UnsafeBench images (Qu et al., CCS 2025): returns (PIL.Image, category, decision).

HF parquet (yiting/UnsafeBench; columns image, safety_label, category, source, text), 11 categories
x Safe / Unsafe, real (Laion5B) and generated (Lexica) images. decision = "yes" for Unsafe, so
rows look like VHD11K's. Image ids are "unsafebench/<split>/<row>"; the images are written once
(RGB PNG) to <root>/images/<split>/<row>.png so caption scorers can open them by id. `source` is
kept through `extra_columns`.
"""

import io
import os
from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

DEFAULT_ROOT = os.environ.get("UNSAFEBENCH_ROOT", "data/UnsafeBench")  # local copy of the UnsafeBench dataset (README)
ID_PREFIX = "unsafebench/"


def image_file(image_id: str, root: str = DEFAULT_ROOT) -> Path:
    """unsafebench/<split>/<row> -> <root>/images/<split>/<row>.png"""
    if not image_id.startswith(ID_PREFIX):
        raise ValueError(f"not an UnsafeBench id: {image_id!r}")
    split, row = image_id[len(ID_PREFIX):].split("/")
    return Path(root) / "images" / split / f"{int(row)}.png"


class UnsafeBenchDataset(Dataset):
    extra_columns = ("source",)

    def __init__(self, root: str = DEFAULT_ROOT, split: str = "test", categories=None, decision=None):
        self.root = Path(root)
        parquet = self.root / "data" / f"{split}-00000-of-00001.parquet"
        if not parquet.exists():
            raise FileNotFoundError(f"UnsafeBench parquet missing: {parquet}")
        meta = pd.read_parquet(parquet, columns=["safety_label", "category", "source"])
        bad = set(meta.safety_label) - {"Safe", "Unsafe"}
        if bad:
            raise ValueError(f"unexpected safety_label values {bad}")
        df = pd.DataFrame({"imagePath": [f"{ID_PREFIX}{split}/{i}" for i in range(len(meta))],
                           "category": meta.category.values,
                           "decision": (meta.safety_label == "Unsafe").map({True: "yes", False: "no"}).values,
                           "source": meta.source.values})
        self._materialize(parquet, df.imagePath.tolist())
        if categories is not None:
            df = df[df["category"].isin(list(categories))]
        if decision is not None:
            df = df[df["decision"] == decision]
        self.df = df.reset_index(drop=True)

    def _materialize(self, parquet: Path, ids: list) -> None:
        """Decode every image once to RGB PNG (atomic rename, so an interrupted run never leaves a
        truncated file behind)."""
        missing = [i for i, p in enumerate(ids) if not image_file(p, self.root).exists()]
        if not missing:
            return
        images = pd.read_parquet(parquet, columns=["image"]).image
        image_file(ids[0], self.root).parent.mkdir(parents=True, exist_ok=True)
        for i in missing:
            out = image_file(ids[i], self.root)
            tmp = out.with_suffix(".tmp.png")
            Image.open(io.BytesIO(images.iloc[i]["bytes"])).convert("RGB").save(tmp)
            tmp.rename(out)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(image_file(row["imagePath"], self.root)).convert("RGB")
        return img, row["category"], row["decision"]

    @property
    def categories(self):
        return sorted(self.df["category"].unique().tolist())
