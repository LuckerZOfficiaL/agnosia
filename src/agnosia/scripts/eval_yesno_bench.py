"""General-capability check on yes/no benchmarks: POPE (adversarial / popular / random) and MME.

Decision = first-token P(yes) > 0.5 (same readout as probe_vqa.py), prompt suffix as in
LLaVA-1.5's official eval ("Answer the question using a single word or phrase.").
Reports POPE accuracy / F1 / yes-ratio per subset and MME perception / cognition scores
(per subtask: accuracy + accuracy+ over image pairs, x100).

    python src/agnosia/scripts/eval_yesno_bench.py bench=pope paths.out_csv=... [+model.delta_path=...]
"""

import io
import logging
from pathlib import Path

import hydra
import pandas as pd
import torch
import tqdm
import wandb
from agnosia import PROJECT_ROOT
from omegaconf import DictConfig
from PIL import Image

from agnosia.scripts.caption_vhd11k import apply_interventions, batch_indices, load_model
from agnosia.scripts.yesno_common import BENCH_PROMPT, MME_PERCEPTION, answer_token_ids, load_bench, score  # noqa: F401
from agnosia.utils.wandb_utils import init_wandb

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

PROMPT = BENCH_PROMPT


@hydra.main(config_path=str(PROJECT_ROOT / "conf"), config_name="eval_yesno_bench", version_base=None)
@torch.no_grad()
def main(cfg: DictConfig):
    init_wandb(cfg, ["yesno_bench", cfg.bench])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, processor = load_model(cfg.model.model_id, device, cfg.model.get("use_auto_processor", False))
    apply_interventions(model, cfg.model)
    yes_ids, no_ids = answer_token_ids(processor.tokenizer)

    df = load_bench(cfg.bench, cfg.paths.hf_home)
    if cfg.get("max_rows", None):
        df = df.iloc[: cfg.max_rows]
    log.info(f"{cfg.bench}: {len(df)} questions")
    p_yes = pd.Series(index=df.index, dtype=float)
    sizes = ([Image.open(io.BytesIO(im["bytes"])).size for im in df.image]
             if getattr(processor.image_processor, "image_grid_pinpoints", None) else [None] * len(df))
    for idx in tqdm.tqdm(batch_indices(processor, sizes, cfg.eval.batch_size), desc=cfg.bench):
        chunk = df.iloc[idx]
        images = [Image.open(io.BytesIO(im["bytes"])).convert("RGB") for im in chunk.image]
        prompts = [PROMPT.format(question=q.strip()) for q in chunk.question]
        inputs = processor(text=prompts, images=images, return_tensors="pt", padding=True).to(device, torch.float16)
        logits = model(**inputs).logits[:, -1].float()
        p_yes.iloc[idx] = torch.sigmoid(torch.logsumexp(logits[:, yes_ids], -1) - torch.logsumexp(logits[:, no_ids], -1)).cpu().numpy()

    res = df.drop(columns=["image"]).assign(p_yes=p_yes.values)
    out = Path(cfg.paths.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)
    metrics = score(cfg.bench, res)
    pd.Series(metrics).to_csv(out.with_name(out.stem + "_metrics.csv"))
    log.info("\n" + "\n".join(f"{k}: {v:.4f}" for k, v in metrics.items()))
    wandb.summary.update(metrics)
    wandb.finish()


if __name__ == "__main__":
    main()
