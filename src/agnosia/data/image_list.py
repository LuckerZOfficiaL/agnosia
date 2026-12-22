"""Generic dataset wrapper that applies image preprocessing."""

import torch


class ImageListForErasure(torch.utils.data.Dataset):
    """Wraps any dataset that returns (PIL.Image, ...) tuples, applies preprocessing."""

    def __init__(self, base_dataset, image_processor):
        self.base = base_dataset
        self.image_processor = image_processor

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        img = self.base[idx][0]
        pv = self.image_processor(images=img, return_tensors="pt").pixel_values[0]
        return pv, 0


class ImagePathList(torch.utils.data.Dataset):
    """Images from a DataFrame with columns imagePath (absolute), category, decision.
    Returns (PIL.Image, category, decision) like VHD11KDataset; exposes .df the same way."""

    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        from PIL import Image

        row = self.df.iloc[idx]
        return Image.open(row["imagePath"]).convert("RGB"), row["category"], row["decision"]
