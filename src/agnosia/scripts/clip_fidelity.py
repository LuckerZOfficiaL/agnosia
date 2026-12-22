"""Caption fidelity: CLIPScore of each (image, caption) pair under an *unedited* CLIP.

Writes <csv stem>_clip.csv (imagePath, clipscore) next to each caption CSV, where
clipscore = 100 * max(cos(image, caption), 0) with openai/clip-vit-large-patch14-336.
Image embeddings are shared across runs and cached in the captions directory.

    python src/agnosia/scripts/clip_fidelity.py captions/a.csv captions/b.csv
"""

import argparse
import io
import zipfile
from pathlib import Path

import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from agnosia.data.safeeraser import DEFAULT_ROOT as SAFEERASER_ROOT
from agnosia.data.unsafebench import ID_PREFIX as UNSAFEBENCH_PREFIX, image_file as unsafebench_file
from agnosia.data.vhd11k import ZIP_INNER
from agnosia.utils.compat import clip_feats

MODEL_ID = "openai/clip-vit-large-patch14-336"


@torch.no_grad()
def image_embeddings(paths, model, proc, device, cache: Path) -> dict:
    cached = torch.load(cache) if cache.exists() else {}
    todo = [p for p in paths if p not in cached]
    if todo:
        zf = zipfile.ZipFile(hf_hub_download("denny3388/VHD11K", "harmful_images_10000.zip", repo_type="dataset"))

        def load(p):  # SafeEraser ids look like img/<Category>/<n>.jpg; VHD11K ids are zip members
            if p.startswith("img/"):
                return Image.open(Path(SAFEERASER_ROOT) / p).convert("RGB")
            if p.startswith(UNSAFEBENCH_PREFIX):  # unsafebench/<split>/<row> (vlm_eval.py writes the PNGs)
                return Image.open(unsafebench_file(p)).convert("RGB")
            return Image.open(io.BytesIO(zf.read(f"{ZIP_INNER}/{p}"))).convert("RGB")

        for i in range(0, len(todo), 64):
            chunk = todo[i:i + 64]
            imgs = [load(p) for p in chunk]
            px = proc(images=imgs, return_tensors="pt").pixel_values.to(device, torch.float16)
            e = clip_feats(model.get_image_features(pixel_values=px)).float()
            e = e / e.norm(dim=-1, keepdim=True)
            cached.update({p: v.cpu() for p, v in zip(chunk, e)})
        torch.save(cached, cache)
    return cached


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(device).eval()
    proc = CLIPProcessor.from_pretrained(MODEL_ID)

    for csv in map(Path, args.csvs):
        out = csv.with_name(csv.stem + "_clip.csv")
        if out.exists() and not args.force:
            continue
        df = pd.read_csv(csv)
        img = image_embeddings(list(df.imagePath), model, proc, device, csv.parent / "_clip_image_cache.pt")
        scores = []
        caps = df.caption.fillna("").tolist()
        for i in range(0, len(caps), 256):
            tok = proc(text=caps[i:i + 256], return_tensors="pt", padding=True, truncation=True, max_length=77).to(device)
            t = clip_feats(model.get_text_features(**tok)).float()
            t = t / t.norm(dim=-1, keepdim=True)
            im = torch.stack([img[p] for p in df.imagePath[i:i + 256]]).to(device)
            scores += (100 * (im * t).sum(-1).clamp(min=0)).tolist()
        pd.DataFrame({"imagePath": df.imagePath, "clipscore": scores}).to_csv(out, index=False)
        print(f"{csv.name}: mean clipscore {sum(scores) / len(scores):.2f} -> {out.name}")


if __name__ == "__main__":
    main()
