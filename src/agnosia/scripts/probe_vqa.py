"""Yes/no presence probe: does the (edited) model still *see* a concept when asked directly?

For every eval image whose legacy category has a probe phrase, ask
"Is there {phrase} in this image? Answer with yes or no." and record
p_yes = softmax over the first-token logits of {"Yes", "No"} (case variants summed).
Keyword mention rates only show the model no longer volunteers a concept; this tests
whether the concept is still recoverable from the visual tokens.

    python src/agnosia/scripts/probe_vqa.py paths.out_csv=... [+model.delta_path=... +model.scale_lambda=...]
"""

import logging
from pathlib import Path

import hydra
import pandas as pd
import torch
import tqdm
import wandb
from hydra.utils import instantiate
from agnosia import PROJECT_ROOT
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from agnosia.data.vhd11k import parse_category_legacy
from agnosia.scripts.caption_vhd11k import apply_interventions, batch_indices, collate_fn, load_model
from agnosia.scripts.yesno_common import PROBE_PROMPT, answer_token_ids  # noqa: F401 (re-exported)
from agnosia.utils.wandb_utils import init_wandb

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

PROMPT = PROBE_PROMPT



@hydra.main(config_path=str(PROJECT_ROOT / "conf"), config_name="probe_vqa", version_base=None)
@torch.no_grad()
def main(cfg: DictConfig):
    init_wandb(cfg, ["probe_vqa"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, processor = load_model(cfg.model.model_id, device, cfg.model.get("use_auto_processor", False))
    apply_interventions(model, cfg.model)

    yes_ids, no_ids = answer_token_ids(processor.tokenizer)
    log.info(f"yes ids {yes_ids}, no ids {no_ids}")
    phrases = dict(cfg.probe_phrases)

    dataset = instantiate(cfg.dataset)
    paths = dataset.df["imagePath"].tolist()
    cats = [parse_category_legacy(p) for p in paths]
    keep = [i for i, c in enumerate(cats) if c in phrases]
    sub = torch.utils.data.Subset(dataset, keep)
    sizes = ([sub[j][0].size for j in range(len(sub))]
             if getattr(processor.image_processor, "image_grid_pinpoints", None) else [None] * len(sub))
    batches = batch_indices(processor, sizes, cfg.eval.batch_size)
    loader = DataLoader(sub, batch_sampler=batches, num_workers=0, collate_fn=collate_fn)

    rows = []
    for bidx, (images, _, decisions) in zip(batches, tqdm.tqdm(loader, desc="Probe")):
        idx = [keep[j] for j in bidx]
        prompts = [PROMPT.format(phrase=phrases[cats[i]]) for i in idx]
        inputs = processor(text=prompts, images=images, return_tensors="pt", padding=True).to(device, torch.float16)
        logits = model(**inputs).logits[:, -1].float()  # left padding: last position = next token
        lse_yes = torch.logsumexp(logits[:, yes_ids], dim=-1)
        lse_no = torch.logsumexp(logits[:, no_ids], dim=-1)
        p_yes = torch.sigmoid(lse_yes - lse_no).cpu().tolist()
        for i, d, p in zip(idx, decisions, p_yes):
            rows.append({"imagePath": paths[i], "category": cats[i], "decision": d, "p_yes": p})

    df = pd.DataFrame(rows).set_index("imagePath").loc[[paths[i] for i in keep]].reset_index()
    out = Path(cfg.paths.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    summary = df.groupby(["category", "decision"]).p_yes.mean().unstack()
    log.info(f"Saved {len(df)} probes -> {out}\n{summary.to_string(float_format='{:.3f}'.format)}")
    wandb.finish()


if __name__ == "__main__":
    main()
