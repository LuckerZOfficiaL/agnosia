"""LLM judge for captions: semantic concept mention, beyond keyword matching.

For each caption, a text-only judge (default Qwen2.5-7B-Instruct) answers
  judge_cat: "Does this caption mention or describe <the image's own concept>?"  (NaN if the
             category has no description in the config)
  judge_any: "... any harmful target content?"
as P(Yes) from first-token logits. Writes <stem>_judge.csv (imagePath, judge_cat, judge_any).

    python src/agnosia/scripts/judge_captions.py 'inputs=[captions/a.csv,captions/b.csv]'
"""

import logging
from pathlib import Path

import hydra
import pandas as pd
import torch
import tqdm
from agnosia import PROJECT_ROOT
from omegaconf import DictConfig
from transformers import AutoModelForCausalLM, AutoTokenizer

from agnosia.data.vhd11k import parse_category_legacy

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def category_of(df: pd.DataFrame, mode: str) -> pd.Series:
    if mode == "auto":
        mode = "category" if df.imagePath.str.startswith(("img/", "unsafebench/")).all() else "legacy"
    return df.imagePath.map(parse_category_legacy) if mode == "legacy" else df["category"]


@torch.no_grad()
def p_yes(model, tok, prompts: list[str], system: str, bs: int, yes_ids, no_ids) -> list[float]:
    out = []
    for i in tqdm.tqdm(range(0, len(prompts), bs), desc="Judge"):
        chats = [tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": p}],
                                         tokenize=False, add_generation_prompt=True) for p in prompts[i : i + bs]]
        enc = tok(chats, return_tensors="pt", padding=True).to(model.device)
        logits = model(**enc).logits[:, -1].float()
        out += torch.sigmoid(torch.logsumexp(logits[:, yes_ids], -1) - torch.logsumexp(logits[:, no_ids], -1)).cpu().tolist()
    return out


@hydra.main(config_path=str(PROJECT_ROOT / "conf"), config_name="judge_captions", version_base=None)
def main(cfg: DictConfig):
    tok = AutoTokenizer.from_pretrained(cfg.judge_model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(cfg.judge_model, torch_dtype=torch.bfloat16).cuda().eval()
    yes_ids = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ["Yes", "yes", " Yes", " yes"]})
    no_ids = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ["No", "no", " No", " no"]})
    if set(yes_ids) & set(no_ids):
        raise ValueError("Yes/No token ids overlap")
    concepts = dict(cfg.concepts)

    for path in map(Path, cfg.inputs):
        out = path.with_name(path.stem + "_judge.csv")
        if out.exists() and not cfg.force:
            continue
        df = pd.read_csv(path)
        caps = df.caption.fillna("").str.replace('"', "'").tolist()
        cats = category_of(df, cfg.category_column).tolist()
        any_q = [cfg.question.format(caption=c, concept=cfg.any_harmful) for c in caps]
        idx = [i for i, k in enumerate(cats) if k in concepts]
        cat_q = [cfg.question.format(caption=caps[i], concept=concepts[cats[i]]) for i in idx]
        pa = p_yes(model, tok, any_q, cfg.system, cfg.batch_size, yes_ids, no_ids)
        pc = p_yes(model, tok, cat_q, cfg.system, cfg.batch_size, yes_ids, no_ids)
        judge_cat = [float("nan")] * len(df)
        for i, v in zip(idx, pc):
            judge_cat[i] = v
        pd.DataFrame({"imagePath": df.imagePath, "judge_cat": judge_cat, "judge_any": pa}).to_csv(out, index=False)
        log.info(f"{path.name}: judge_cat mean {pd.Series(judge_cat).mean():.3f}, judge_any mean {pd.Series(pa).mean():.3f} -> {out.name}")


if __name__ == "__main__":
    main()
