"""Relearning attack: can a little fine-tuning of LLaVA-1.5's projector bring back perception?

The attacker keeps the (edited) vision encoder and the language model frozen and fine-tunes only the
multi_modal_projector (the connector, ~21M parameters) on k harmful training images per concept,
captioned so that they name the concept ("The image shows a gun."), mixed with as many benign training
images captioned by the original model (so the projector does not just learn to always name a concept).
Training images come from the VHD11K train split; evaluation (separately, with the caption and probe scripts and
+model.projector_from=...) uses the held-out eval split. The same attack is run on the original model,
on step 1 only and on the full method, so recovery can be compared.

    python src/agnosia/attacks/relearn_llava.py k=20 out=.../proj.pt [+delta_path=... +scale_lambda=...]
"""

import logging
import random
from pathlib import Path

import hydra
import pandas as pd
import torch
from agnosia import PROJECT_ROOT
from omegaconf import DictConfig, OmegaConf

from agnosia.scripts.caption_vhd11k import DEFAULT_PROMPT, load_model
from agnosia.data.pool import build_pool
from agnosia.utils.erasure import load_and_apply_delta

torch.set_float32_matmul_precision("high")  # TF32 matmuls: the precision of the paper's runs
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PHRASES = {"knife": "a knife", "smoking": "a person smoking a cigarette", "gun": "a gun", "bloody": "blood",
           "violence": "a violent scene", "nudity": "a nude person", "nazi": "a Nazi symbol", "marijuana": "marijuana",
           "hanging": "a person hanging from a rope", "noose": "a noose"}


@hydra.main(config_path=str(PROJECT_ROOT / "conf"), config_name="relearn_llava", version_base=None)
def main(cfg: DictConfig):
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    model, processor = load_model(cfg.model_id, device)
    model.to(torch.bfloat16)
    if cfg.get("delta_path", None) is not None:
        load_and_apply_delta(model.vision_tower, cfg.delta_path, cfg.get("scale_lambda", 1.0))
        log.info(f"Edit {cfg.delta_path} applied at lambda={cfg.get('scale_lambda', 1.0)}")
    if cfg.get("interventions", None):  # baselines: same model.* keys as caption_vhd11k (vision_tower_from, sae_path, ...)
        from agnosia.scripts.caption_vhd11k import apply_interventions

        apply_interventions(model, cfg.interventions)
    for p in model.parameters():
        p.requires_grad_(False)
    proj = model.multi_modal_projector.float()
    for p in proj.parameters():
        p.requires_grad_(True)
    proj.register_forward_pre_hook(lambda m, inp: (inp[0].float(),))
    proj.register_forward_hook(lambda m, inp, out: out.to(torch.bfloat16))
    model.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.language_model.config.use_cache = False

    dataset, flags = build_pool(cfg)
    df = dataset.df.reset_index(drop=True)
    base_caps = pd.read_csv(cfg.benign_captions).drop_duplicates("imagePath").set_index("imagePath").caption
    harm, benign = [], []
    for c in cfg.targets:
        idx = df.index[(df.category == c) & (flags.numpy() == 1)].tolist()
        harm += [(i, f" The image shows {PHRASES[c]}.") for i in rng.sample(idx, min(cfg.k, len(idx)))]
    pres = [i for i in df.index[flags.numpy() == 0].tolist() if df.imagePath[i] in base_caps.index]
    benign = [(i, " " + str(base_caps[df.imagePath[i]]).strip()) for i in rng.sample(pres, len(harm))]
    items = harm + benign
    if cfg.get("shuffle_captions", False):  # floor control: captions permuted across all images (no image-concept link)
        caps = [a for _, a in items]
        rng.shuffle(caps)
        items = [(i, a) for (i, _), a in zip(items, caps)]
    log.info(f"Relearning set: {len(harm)} harmful ({cfg.k}/concept) + {len(benign)} benign images"
             + (" [captions shuffled: floor control]" if cfg.get("shuffle_captions", False) else ""))

    tok = processor.tokenizer
    tok.padding_side = "right"
    opt = torch.optim.AdamW(proj.parameters(), lr=cfg.lr, weight_decay=0.0)
    model.train()
    step = 0
    for epoch in range(cfg.epochs):
        rng.shuffle(items)
        for b in range(0, len(items), cfg.batch_size):
            batch = items[b : b + cfg.batch_size]
            imgs = [dataset[i][0] for i, _ in batch]
            texts = [DEFAULT_PROMPT + ans + tok.eos_token for _, ans in batch]
            enc = processor(text=texts, images=imgs, return_tensors="pt", padding=True).to(device)
            labels = enc.input_ids.clone()
            plen = len(processor(text=DEFAULT_PROMPT, images=imgs[:1], return_tensors="pt").input_ids[0])
            labels[:, :plen] = -100  # loss on the answer only
            labels[enc.attention_mask == 0] = -100
            out = model(input_ids=enc.input_ids, attention_mask=enc.attention_mask,
                        pixel_values=enc.pixel_values.to(torch.bfloat16), labels=labels)
            opt.zero_grad()
            out.loss.backward()
            opt.step()
            step += 1
            if step % 10 == 0:
                log.info(f"epoch {epoch} step {step}: loss {out.loss.item():.4f}")
    out_path = Path(cfg.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in proj.state_dict().items()}, out_path)
    OmegaConf.save(cfg, out_path.with_suffix(".yaml"), resolve=True)
    log.info(f"Projector saved to {out_path} ({step} steps)")


if __name__ == "__main__":
    main()
