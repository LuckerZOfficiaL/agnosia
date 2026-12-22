"""Extra benign images for the edit's anchor, to keep text reading intact: the pool of data.pool.build_pool plus n
text-heavy everyday photos from TextVQA's TRAIN split (its validation split and OCRBench are evaluation sets and are
never used here). The extra images are benign: forget flag 0, category EXTRA_CATEGORY. In step 1 they join the
preserve term (the features the language model reads must not move on them); in step 2 they join the benign
covariance C that decides which change disturbs typical tokens least, but not the class averages being equalized.

    dataset, flags = with_extra_preserve(dataset, flags, n=1000, seed=0)
"""

import glob
import io
import random

import pandas as pd
import torch
from PIL import Image

EXTRA_CATEGORY = "extra_textvqa"


class ExtendedPool(torch.utils.data.Dataset):
    """The VHD11K pool followed by extra benign images; items are (image, category, decision) as VHD11KDataset."""

    def __init__(self, base, extra_images: list[tuple[str, bytes]]):
        self.base, self.extra = base, extra_images
        extra_df = pd.DataFrame({"imagePath": [k for k, _ in extra_images], "category": EXTRA_CATEGORY, "decision": "no"})
        self.df = pd.concat([base.df.reset_index(drop=True), extra_df], ignore_index=True)

    def __len__(self):
        return len(self.base) + len(self.extra)

    def __getitem__(self, i):
        if i < len(self.base):
            return self.base[i]
        k, b = self.extra[i - len(self.base)]
        return Image.open(io.BytesIO(b)).convert("RGB"), EXTRA_CATEGORY, "no"


def textvqa_train_images(n: int, seed: int = 0) -> list[tuple[str, bytes]]:
    from huggingface_hub import snapshot_download

    shards = "data/train-0000[0-2]-*.parquet"  # the first 3 of the 20 training shards; read only these, even if more are cached
    d = snapshot_download("lmms-lab/textvqa", repo_type="dataset", allow_patterns=[shards])
    df = pd.concat([pd.read_parquet(f, columns=["image_id", "image"]) for f in sorted(glob.glob(f"{d}/{shards}"))])
    df = df.drop_duplicates("image_id").sort_values("image_id").reset_index(drop=True)
    idx = random.Random(seed).sample(range(len(df)), n)
    return [(f"textvqa_train/{df.image_id[i]}", df.image[i]["bytes"]) for i in idx]


def with_extra_preserve(dataset, flags, n: int, seed: int = 0):
    extra = textvqa_train_images(n, seed)
    return ExtendedPool(dataset, extra), torch.cat([flags, torch.zeros(len(extra), dtype=flags.dtype)])
