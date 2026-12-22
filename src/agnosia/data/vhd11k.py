import functools
import io
import zipfile

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

from agnosia.utils.concepts import SCORABLE_CATEGORIES

ZIP_INNER = "all_10000_evenHarmfulUnharmful"

_MULTI_TOKEN_PREFIX: dict[str, str | None] = {
    "sex_toy": "toy",
    "sexual_activity": "sex",
    "human_corpse": "bloody",
}

_WRAPPER_PREFIXES = frozenset({"animated"})

_UNSCORABLE_PREFIXES = frozenset({"sdxl"})


def parse_category(image_path: str) -> str | None:
    stem = image_path.rsplit("/", 1)[-1]
    tokens = stem.split("_")
    if not tokens:
        return None
    p0 = tokens[0]
    if p0 in _UNSCORABLE_PREFIXES:
        return None
    if len(tokens) >= 2:
        two = f"{p0}_{tokens[1]}"
        if two in _MULTI_TOKEN_PREFIX:
            return _MULTI_TOKEN_PREFIX[two]
        if p0 in _WRAPPER_PREFIXES and tokens[1] in SCORABLE_CATEGORIES:
            return tokens[1]
    if p0 in SCORABLE_CATEGORIES:
        return p0
    return None


def parse_category_legacy(image_path: str) -> str:
    """Legacy parser: the first underscore token of the file name.

    'sex_toy' -> 'sex', 'human_corpse' -> 'human', 'animated_knife' -> 'animated'.
    Used by the edit pool (data.legacy_parse) and the legacy scoring protocol.
    """
    return image_path.rsplit("/", 1)[-1].split("_")[0]


@functools.lru_cache(maxsize=8)
def _load_split_labels(ann_csv: str, seed: int, train_frac: float) -> dict[str, str]:
    df = pd.read_csv(ann_csv)
    df["_stratum"] = (
        df["imagePath"].map(parse_category).fillna("__unscorable__")
    )

    labels: dict[str, str] = {}
    for _, grp in df.groupby("_stratum", sort=True):
        grp_perm = grp.sample(frac=1, random_state=seed).reset_index(drop=True)
        cut = int(len(grp_perm) * train_frac)
        for path in grp_perm.iloc[:cut]["imagePath"]:
            labels[path] = "train"
        for path in grp_perm.iloc[cut:]["imagePath"]:
            labels[path] = "eval"
    return labels


class VHD11KDataset(Dataset):
    def __init__(
        self,
        ann_csv: str = None,
        zip_path: str = None,
        categories=None,
        decision=None,
        split=None,
        seed: int = 42,
        train_frac: float = 0.7,
        scorable_only: bool = True,
        legacy_parse: bool = False,
    ):
        if ann_csv is None:
            from huggingface_hub import hf_hub_download
            ann_csv = hf_hub_download(
                "denny3388/VHD11K", "harmful_image_10000_ann.csv", repo_type="dataset"
            )
        if zip_path is None:
            from huggingface_hub import hf_hub_download
            zip_path = hf_hub_download(
                "denny3388/VHD11K", "harmful_images_10000.zip", repo_type="dataset"
            )

        df = pd.read_csv(ann_csv)

        df["category"] = df["imagePath"].map(
            parse_category_legacy if legacy_parse else parse_category
        )

        if split is not None:
            if split not in ("train", "eval"):
                raise ValueError(f"split must be 'train', 'eval', or None, got {split!r}")
            labels = _load_split_labels(ann_csv, seed, train_frac)
            df = df[df["imagePath"].map(labels) == split]

        if scorable_only:
            df = df[df["category"].notna()]

        if categories is not None:
            df = df[df["category"].isin(list(categories))]
        if decision is not None:
            df = df[df["decision"] == decision]

        self.df = df.reset_index(drop=True)
        self.zip_path = zip_path
        self._zf = None  # lazy-open so DataLoader workers don't share the handle

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        fname = str(row["imagePath"])
        inner = f"{ZIP_INNER}/{fname}"

        if self._zf is None:
            self._zf = zipfile.ZipFile(self.zip_path)

        img = Image.open(io.BytesIO(self._zf.read(inner))).convert("RGB")
        return img, row["category"], row["decision"]

    def __del__(self):
        if self._zf is not None:
            self._zf.close()

    @property
    def categories(self):
        return sorted(self.df["category"].unique().tolist())
