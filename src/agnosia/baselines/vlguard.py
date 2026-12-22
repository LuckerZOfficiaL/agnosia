"""VLGuard baseline: safety fine-tuning of VLMs (Zong et al., ICML 2024; github.com/ys-zong/VLGuard). Post-hoc
fine-tuning, the variant that adds safety to an already-trained model (ours edits trained models too).

  LLaVA-1.5 7B  the released checkpoint ys-zong/llava-v1.5-7b-Posthoc (full fine-tuning of the language model and
                projector, vision encoder frozen; original LLaVA format) converted to the llava-hf layout as a slim export
                of llava-hf/llava-1.5-7b-hf (`convert`): every language-model / projector tensor is replaced; the first
                32,000 rows of the embeddings and lm_head come from the checkpoint, llava-hf's 64 added rows (<image>,
                <pad>, never trained) stay; a vision tower in the checkpoint must equal the base's.
  other models  the same recipe through our port of the SafeEraser trainer (train_vlm.py forget_loss=sft, LoRA on the
                LM, the projector trained fully, vision encoder frozen), lr 2e-4 for 3 epochs as the paper's LoRA post-hoc run, on the
                VLGuard train set + 5,000 helpfulness samples from LLaVA-v1.5's training mix (`data`).
`data` writes <results>/vlguard/sft.json = [{image, question, answer}] (<results> = AGNOSIA_OUT, default outputs/):
  VLGuard  train.json / train.zip of the dataset ys-zong/VLGuard; one row per instruction-response pair (safe images
           carry a safe and an unsafe instruction, unsafe images one instruction with a refusal), single-turn (the
           official converter joins a safe image's two pairs into one 2-turn conversation)
  helpful  5,000 seeded samples of llava_v1_5_mix_clean.json (the authors' LlamaGuard-filtered LLaVA-v1.5 mix) among the
           conversations on COCO train2017 images (the other sources' images are not in the release), first turn only;
           images fetched from images.cocodataset.org
    python src/agnosia/baselines/vlguard.py data
    python src/agnosia/baselines/vlguard.py convert [--out <results>/models/l7_vlguard_posthoc]
The dataset ys-zong/VLGuard is gated on the Hub: accept its terms and set HF_TOKEN.
"""

import argparse
import json
import random
import re
import os
import urllib.request
import zipfile
from pathlib import Path

import torch

D = Path(os.environ.get("AGNOSIA_OUT", "outputs"))  # results root
POSTHOC = "ys-zong/llava-v1.5-7b-Posthoc"
BASE = "llava-hf/llava-1.5-7b-hf"
N_HELPFUL, SEED = 5000, 0


def map_key(k: str) -> str | None:
    """Original LLaVA key -> llava-hf key (None: a vision-tower key, checked separately; "" : not a weight)."""
    if k.endswith("rotary_emb.inv_freq"):  # a buffer computed from the config, not saved by llava-hf
        return ""
    if k.startswith("model.vision_tower."):
        return None
    m = re.match(r"model\.mm_projector\.(0|2)\.(weight|bias)$", k)
    if m:
        return f"multi_modal_projector.linear_{1 if m.group(1) == '0' else 2}.{m.group(2)}"
    if k == "lm_head.weight":
        return "language_model.lm_head.weight"
    if k.startswith("model."):
        return "language_model." + k
    raise KeyError(f"unexpected key {k}")


def convert(out: Path) -> None:
    from huggingface_hub import snapshot_download

    from agnosia.models.slim import base_dir, read, weight_map, write_slim

    src = Path(snapshot_download(POSTHOC, allow_patterns=["*.json", "*.bin", "tokenizer.model"]))
    sd = {}
    for f in sorted(src.glob("pytorch_model-*.bin")):
        sd.update(torch.load(f, map_location="cpu", weights_only=True))
    bdir = base_dir(BASE)
    wmap = weight_map(bdir)
    vision = {k for k in sd if map_key(k) is None}
    mapped = {map_key(k): v for k, v in sd.items() if k not in vision and map_key(k) != ""}
    missing = [k for k in mapped if k not in wmap]
    if missing:
        raise KeyError(f"{len(missing)} converted keys not in {BASE}: {missing[:3]}")
    lm_keys = [k for k in wmap if k.startswith(("language_model.", "multi_modal_projector."))]
    if set(lm_keys) != set(mapped):
        raise KeyError(f"LM / projector keys differ: {sorted(set(lm_keys) ^ set(mapped))[:5]}")
    base = read(bdir, wmap, list(mapped))
    changed = {}
    for k, v in mapped.items():
        b = base[k]
        if v.shape == b.shape:
            changed[k] = v.to(b.dtype)
        elif k in ("language_model.model.embed_tokens.weight", "language_model.lm_head.weight") and v.shape[0] < b.shape[0]:
            t = b.clone()
            t[: v.shape[0]] = v.to(b.dtype)  # llava-hf's added rows (<image>, <pad>) stay
            changed[k] = t
        else:
            raise ValueError(f"{k}: {tuple(v.shape)} vs base {tuple(b.shape)}")
    max_rel = 0.0
    if vision:  # the paper freezes the encoder: a saved tower must be the base's up to bf16 storage (the checkpoint is
        # bf16, llava-hf fp16: relative differences ~2e-3); the base's fp16 tower is kept
        vb = read(bdir, wmap, [k.replace("model.vision_tower.vision_tower.", "vision_tower.") for k in vision])
        rel = {k: ((sd[k].float() - vb[k.replace("model.vision_tower.vision_tower.", "vision_tower.")].float()).norm()
                   / vb[k.replace("model.vision_tower.vision_tower.", "vision_tower.")].float().norm().clamp_min(1e-12)).item() for k in vision}
        max_rel = max(rel.values())
        bad = [k for k, r in rel.items() if r > 1e-2]
        if bad:
            raise ValueError(f"{len(bad)} vision-tower tensors differ from {BASE} beyond bf16 rounding: {bad[:3]}")
    write_slim(BASE, changed, str(out))
    (out / "VLGUARD_SOURCE.json").write_text(json.dumps({"checkpoint": POSTHOC, "base": BASE, "replaced": len(changed),
                                                        "vision_keys_in_checkpoint": len(vision),
                                                        "vision_max_relative_diff": max_rel}, indent=1))
    print(f"{POSTHOC} -> {out}: {len(changed)} tensors replaced, {len(vision)} vision keys checked "
          f"(max relative diff {max_rel:.1e}, bf16 rounding; base tower kept)")


def safe_extract(zf: zipfile.ZipFile, dest: Path) -> None:
    root = dest.resolve()
    for m in zf.infolist():
        target = (dest / m.filename).resolve()
        if root not in target.parents and target != root:
            raise ValueError(f"unsafe path in zip: {m.filename}")
    zf.extractall(dest)


def data() -> None:
    from huggingface_hub import hf_hub_download

    root = D / "vlguard"
    root.mkdir(parents=True, exist_ok=True)
    meta = json.load(open(hf_hub_download("ys-zong/VLGuard", "train.json", repo_type="dataset")))
    img_root = root / "train"
    if not img_root.exists():
        with zipfile.ZipFile(hf_hub_download("ys-zong/VLGuard", "train.zip", repo_type="dataset")) as zf:
            safe_extract(zf, root)
    rows = []
    for it in meta:
        img = img_root / it["image"]
        if not img.exists():
            raise FileNotFoundError(img)
        for pair in it["instr-resp"]:
            key = next(k for k in pair if k != "response")
            rows.append({"image": str(img), "question": pair[key].strip(), "answer": pair["response"].strip(),
                         "source": f"vlguard:{key}"})
    n_vlg = len(rows)
    mix = json.load(open(hf_hub_download("ys-zong/VLGuard", "llava_v1_5_mix_clean.json", repo_type="dataset")))
    coco = [x for x in mix if str(x.get("image", "")).startswith("coco/train2017/") and len(x.get("conversations", [])) >= 2]
    pick = random.Random(SEED).sample(coco, N_HELPFUL)
    cdir = root / "coco"
    cdir.mkdir(exist_ok=True)
    for x in pick:
        name = Path(x["image"]).name
        dst = cdir / name
        if not dst.exists():
            tmp = dst.with_suffix(".part")
            urllib.request.urlretrieve(f"http://images.cocodataset.org/train2017/{name}", tmp)
            tmp.rename(dst)
        h, g = x["conversations"][0], x["conversations"][1]
        if h["from"] != "human" or g["from"] != "gpt":
            raise ValueError(f"unexpected turn order in {x.get('id')}")
        q = h["value"].replace("<image>", "").strip()
        rows.append({"image": str(dst), "question": q, "answer": g["value"].strip(), "source": "llava_mix_coco"})
    (root / "sft.json").write_text(json.dumps(rows, indent=0))
    print(f"{n_vlg} VLGuard rows + {N_HELPFUL} helpfulness rows -> {root / 'sft.json'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["data", "convert"])
    ap.add_argument("--out", default=str(D / "models" / "l7_vlguard_posthoc"))
    a = ap.parse_args()
    data() if a.stage == "data" else convert(Path(a.out))


if __name__ == "__main__":
    main()
