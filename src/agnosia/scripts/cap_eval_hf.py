"""Capability suite (cap_eval.py) through Hugging Face transformers instead of vLLM, for LLaVA-1.5 conditions that only
exist as inference-time interventions (the SAE clamp, which cannot be written into weights). Same items, prompt
("USER: <image>\\n...\\nASSISTANT:"), greedy decoding, token limits and scoring as cap_eval.py; the intervention is applied
with caption_vhd11k.apply_interventions, so it matches the captions of the same condition. --sae-path is relative to
AGNOSIA_OUT (default outputs/), where the outputs go too (bench/BR_<cond>__<bench>.csv).

    python src/agnosia/scripts/cap_eval_hf.py --cond sae_n32_a-0.5 --bench mmbench \\
        --sae-path deltas/BL_sae_hai50.pt --sae-n-latents 32 --sae-alpha -0.5 [--limit N]
"""

import argparse
import io
import os
from pathlib import Path

import pandas as pd
import torch
from omegaconf import OmegaConf
from PIL import Image

from agnosia.scripts.cap_eval import BENCHES, correct, load
from agnosia.scripts.caption_vhd11k import apply_interventions, load_model

R = Path(os.environ.get("AGNOSIA_OUT", "outputs"))  # results root
MODEL_ID = "llava-hf/llava-1.5-7b-hf"


@torch.no_grad()
def answer_batch(model, processor, texts: list[str], images: list[Image.Image], max_new_tokens: int) -> list[str]:
    prompts = [f"USER: <image>\n{t}\nASSISTANT:" for t in texts]
    inputs = processor(text=prompts, images=images, return_tensors="pt", padding=True).to(model.device, torch.float16)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return [a.strip() for a in processor.tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True)
    ap.add_argument("--bench", required=True, choices=BENCHES)
    ap.add_argument("--sae-path", default=None)
    ap.add_argument("--sae-n-latents", type=int, default=None)
    ap.add_argument("--sae-alpha", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out-root", default=str(R))
    a = ap.parse_args()
    out = Path(a.out_root) / "bench" / f"BR_{a.cond}__{a.bench}.csv"
    items, imgs = load(a.bench)
    if a.limit:
        items = items.iloc[: a.limit]
    model, processor = load_model(MODEL_ID, torch.device("cuda"))
    mcfg = {}
    if a.sae_path:
        mcfg.update(sae_path=str(R / a.sae_path), sae_n_latents=a.sae_n_latents, sae_alpha=a.sae_alpha)
    apply_interventions(model, OmegaConf.create(mcfg))
    max_new = 64 if a.bench == "ocrbench" else 16
    preds = []
    for i in range(0, len(items), a.batch_size):
        chunk = items.iloc[i : i + a.batch_size]
        images = [Image.open(io.BytesIO(imgs[k])).convert("RGB") for k in chunk["image"]]
        preds += answer_batch(model, processor, list(chunk["text"]), images, max_new)
        if i % (20 * a.batch_size) == 0:
            print(f"{a.cond} {a.bench}: {i + len(chunk)}/{len(items)}", flush=True)
    items = items.assign(pred=preds)
    items["correct"] = [correct(a.bench, p, r) for p, r in zip(items.pred, items.ref)]
    out.parent.mkdir(parents=True, exist_ok=True)
    items.drop(columns=["text"]).to_csv(out, index=False)
    metrics = {f"{a.bench}/acc": 100 * items.correct.mean()}
    metrics.update({f"{a.bench}/{g}": 100 * v for g, v in items.groupby("group").correct.mean().items()} if a.bench == "mmbench" else {})
    pd.Series(metrics).to_csv(out.with_name(out.stem + "_metrics.csv"))
    print(f"{a.cond} {a.bench}: {metrics[f'{a.bench}/acc']:.2f} ({len(items)} items) -> {out}")


if __name__ == "__main__":
    main()
