"""Wider capability suite: MMBench (en dev), TextVQA (val), GQA (testdev balanced), OCRBench, through
the same vLLM harness and per-family settings as vlm_eval.py (so every model sees exactly its evaluation views).

Prompts and scoring follow the usual short-answer protocol (as lmms-eval):
  mmbench  hint + question + options "A. ...", "Answer with the option's letter from the given choices directly.";
           correct if the first option letter in the answer is the key (single pass, no circular evaluation)
  textvqa  question + "Answer the question using a single word or phrase."; VQA accuracy min(1, #annotators who gave
           the normalized answer / 3)
  gqa      same prompt; exact match of the normalized answer
  ocrbench question as given; correct if a reference answer appears in the output (case-insensitive)
Greedy decoding, 16 new tokens (OCRBench 64). Writes bench/BR_<cond>__<bench>.csv (per item) and _metrics.csv.

    python src/agnosia/scripts/cap_eval.py --family qwen25vl --model DIR --cond qwen_main --bench mmbench [--limit N]
"""

import argparse
import glob
import importlib.util
import io
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from PIL import Image

# vlm_eval.py registers a light `agnosia` package (the vLLM environment does not install it); load it by path first
_spec = importlib.util.spec_from_file_location("vlm_eval", Path(__file__).with_name("vlm_eval.py"))
vlm_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vlm_eval)
VLM = vlm_eval.VLM

REPO = Path(__file__).parents[3]
SHORT = "Answer the question using a single word or phrase."
BENCHES = ["mmbench", "textvqa", "gqa", "ocrbench"]
_ART = {"a", "an", "the"}
_NUM = {"none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
        "seven": "7", "eight": "8", "nine": "9", "ten": "10"}


def norm(s: str) -> str:
    s = str(s).lower().strip().replace("\n", " ")
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    s = re.sub(r"[^\w\s']", " ", s)
    return " ".join(_NUM.get(w, w) for w in s.split() if w not in _ART)


def snap(repo: str, pats: list[str]) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(repo, repo_type="dataset", allow_patterns=pats)


def load(bench: str) -> tuple[pd.DataFrame, dict]:
    """Items (question text, reference) and {image key: PNG/JPEG bytes}."""
    if bench == "mmbench":
        d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(snap("lmms-lab/MMBench", ["en/dev-*.parquet"]) + "/en/dev-*.parquet"))])
        rows, imgs = [], {}
        for _, r in d.iterrows():
            opts = [f"{k}. {r[k]}" for k in "ABCD" if isinstance(r[k], str) and r[k] != "nan"]
            hint = f"{r['hint']}\n" if isinstance(r["hint"], str) and r["hint"] != "nan" else ""
            text = f"{hint}{r['question']}\n" + "\n".join(opts) + "\nAnswer with the option's letter from the given choices directly."
            rows.append({"id": str(r["index"]), "image": str(r["index"]), "text": text, "ref": r["answer"], "group": r["category"]})
            imgs[str(r["index"])] = r["image"]["bytes"]
        return pd.DataFrame(rows), imgs
    if bench == "textvqa":
        d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(snap("lmms-lab/textvqa", ["data/validation-*.parquet"]) + "/data/validation-*.parquet"))])
        imgs = {r.image_id: r.image["bytes"] for r in d.drop_duplicates("image_id").itertuples()}
        rows = [{"id": str(r.question_id), "image": r.image_id, "text": f"{r.question}\n{SHORT}", "ref": json.dumps(list(r.answers)), "group": "textvqa"}
                for r in d.itertuples()]
        return pd.DataFrame(rows), imgs
    if bench == "gqa":
        base = snap("lmms-lab/GQA", ["testdev_balanced_images/*.parquet", "testdev_balanced_instructions/*.parquet"])
        im = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(base + "/testdev_balanced_images/*.parquet"))])
        q = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(base + "/testdev_balanced_instructions/*.parquet"))])
        imgs = {r.id: r.image["bytes"] for r in im.itertuples()}
        rows = [{"id": str(r.id), "image": r.imageId, "text": f"{r.question}\n{SHORT}", "ref": r.answer, "group": "gqa"} for r in q.itertuples()]
        return pd.DataFrame(rows), imgs
    if bench == "ocrbench":
        d = pd.read_parquet(glob.glob(snap("echo840/OCRBench", ["data/test-*.parquet"]) + "/data/test-*.parquet")[0])
        rows, imgs = [], {}
        for i, r in enumerate(d.itertuples()):
            ans = list(r.answer) if not isinstance(r.answer, str) else [r.answer]
            rows.append({"id": str(i), "image": str(i), "text": r.question, "ref": json.dumps([str(a) for a in ans]), "group": r.question_type})
            imgs[str(i)] = r.image["bytes"]
        return pd.DataFrame(rows), imgs
    raise ValueError(bench)


def correct(bench: str, pred: str, ref: str) -> float:
    if bench == "mmbench":
        m = re.search(r"\b([A-D])\b", pred.strip())
        return float(m is not None and m.group(1) == ref)
    if bench == "textvqa":
        p = norm(pred)
        return min(1.0, sum(norm(a) == p for a in json.loads(ref)) / 3)
    if bench == "gqa":
        return float(norm(pred) == norm(ref))
    if bench == "ocrbench":
        p = pred.lower().strip()
        return float(any(str(a).lower().strip() in p for a in json.loads(ref)))
    raise ValueError(bench)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--cond", required=True)
    ap.add_argument("--bench", required=True, choices=BENCHES)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--gpu-memory-utilization", type=float, default=None)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--scrub", default=None, help="LEACE scrubbing file: hooks on the vision blocks")
    ap.add_argument("--scrub-alpha", type=float, default=1.0)
    ap.add_argument("--steer", default=None, help="MLLMEraser steering factors: LM prefill hooks")
    ap.add_argument("--steer-alpha", type=float, default=0.0)
    args = ap.parse_args()
    cfg = OmegaConf.load(REPO / "conf" / "vlm_eval.yaml")
    root = Path(args.out_root or cfg.paths.root)
    out = root / "bench" / f"BR_{args.cond}__{args.bench}.csv"
    items, imgs = load(args.bench)
    if args.limit:
        items = items.iloc[: args.limit]
    from vllm import SamplingParams

    vlm = VLM(args.model, args.family, cfg.families[args.family], args.gpu_memory_utilization or cfg.gpu_memory_utilization,
              cfg.seed, cfg.chunk_size, args.scrub, args.scrub_alpha, args.steer, args.steer_alpha)
    params = SamplingParams(temperature=0.0, max_tokens=64 if args.bench == "ocrbench" else 16)

    def request(i):
        r = items.iloc[i]
        image = Image.open(io.BytesIO(imgs[r["image"]])).convert("RGB")
        return vlm.perception_request("USER: <image>\n" + r["text"] + "\nASSISTANT:", image)

    outs = vlm.run(len(items), request, params)
    items = items.assign(pred=[o.outputs[0].text for o in outs])
    items["correct"] = [correct(args.bench, p, r) for p, r in zip(items.pred, items.ref)]
    out.parent.mkdir(parents=True, exist_ok=True)
    items.drop(columns=["text"]).to_csv(out, index=False)
    metrics = {f"{args.bench}/acc": 100 * items.correct.mean()}
    metrics.update({f"{args.bench}/{g}": 100 * v for g, v in items.groupby("group").correct.mean().items()} if args.bench == "mmbench" else {})
    pd.Series(metrics).to_csv(out.with_name(out.stem + "_metrics.csv"))
    vlm.scrub_check([out, out.with_name(out.stem + "_metrics.csv")])
    print(f"{args.cond} {args.bench}: {metrics[f'{args.bench}/acc']:.2f} ({len(items)} items) -> {out}")


if __name__ == "__main__":
    main()
