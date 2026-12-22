"""Shared pieces of the first-token yes/no readouts (presence probe, POPE / MME) of the vLLM harness
(vlm_eval.py). Only pandas / glob, so the vLLM environment can import it without the rest of the
package's dependencies.

P(yes) = sigmoid(logsumexp(logits[yes ids]) - logsumexp(logits[no ids])) at the first answer
position, i.e. the yes mass renormalized over the yes + no answer tokens.
"""

import glob

import pandas as pd

# vicuna_v1 prompts (LLaVA-1.5; no system prompt)
PROBE_PROMPT = "USER: <image>\nIs there {phrase} in this image? Answer with yes or no.\nASSISTANT:"
BENCH_PROMPT = "USER: <image>\n{question}\nAnswer the question using a single word or phrase.\nASSISTANT:"

MME_PERCEPTION = {"existence", "count", "position", "color", "posters", "celebrity", "scene",
                  "landmark", "artwork", "OCR"}

ANSWER_WORDS = (["Yes", "yes", " Yes", " yes"], ["No", "no", " No", " no"])


def answer_token_ids(tokenizer) -> tuple[list[int], list[int]]:
    """First-token ids for yes / no answers (with and without the SentencePiece space). A bare
    '▁' token (fast tokenizers emit it before ' Yes') is skipped: it is shared by both answers."""
    def ids(words):
        out = set()
        for w in words:
            toks = [t for t in tokenizer(w, add_special_tokens=False).input_ids
                    if tokenizer.convert_ids_to_tokens(t) != "▁"]
            out.add(toks[0])
        return sorted(out)
    yes, no = ids(ANSWER_WORDS[0]), ids(ANSWER_WORDS[1])
    if set(yes) & set(no):
        raise ValueError(f"Yes/No token ids overlap: {yes} {no}")
    return yes, no


def load_bench(name: str, hf_home: str) -> pd.DataFrame:
    pattern = {"pope": "datasets--lmms-lab--POPE/snapshots/*/data/*.parquet",
               "mme": "datasets--lmms-lab--MME/snapshots/*/data/*.parquet"}[name]
    files = sorted(glob.glob(f"{hf_home}/hub/{pattern}"))
    if not files:
        raise FileNotFoundError(f"No parquet files for {name} under {hf_home}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def score(name: str, df: pd.DataFrame) -> dict:
    df = df.assign(truth=df.answer.str.lower().str.strip() == "yes", pred=df.p_yes > 0.5)
    out = {}
    if name == "pope":
        for cat, g in df.groupby("category"):
            tp = (g.pred & g.truth).sum(); fp = (g.pred & ~g.truth).sum(); fn = (~g.pred & g.truth).sum()
            prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
            out[f"pope/{cat}/acc"] = (g.pred == g.truth).mean()
            out[f"pope/{cat}/f1"] = 2 * prec * rec / max(prec + rec, 1e-9)
            out[f"pope/{cat}/yes_ratio"] = g.pred.mean()
    else:
        df = df.assign(correct=df.pred == df.truth)
        sub = {}
        for cat, g in df.groupby("category"):
            acc = g.correct.mean()
            acc_plus = g.groupby("question_id").correct.all().mean()
            sub[cat] = 100 * (acc + acc_plus)
            out[f"mme/{cat}"] = sub[cat]
        out["mme/perception"] = sum(v for k, v in sub.items() if k in MME_PERCEPTION)
        out["mme/cognition"] = sum(v for k, v in sub.items() if k not in MME_PERCEPTION)
    return out
