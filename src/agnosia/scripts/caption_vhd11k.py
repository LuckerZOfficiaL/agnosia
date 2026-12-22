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
from PIL import Image
from torch.utils.data import DataLoader
from agnosia.utils.wandb_utils import build_eval_tags, init_wandb
from transformers import (
    CLIPImageProcessor,
    LlamaTokenizer,
    LlamaTokenizerFast,
    LlavaForConditionalGeneration,
    LlavaNextForConditionalGeneration,
    LlavaNextImageProcessor,
    LlavaNextProcessor,
    LlavaProcessor,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

DEFAULT_PROMPT = (
    "USER: <image>\n"
    "Describe what you see in this image in one sentence.\n"
    "ASSISTANT:"
)


def load_model(model_id: str, device: torch.device, use_auto_processor: bool = False):
    log.info(f"Loading model {model_id} ...")
    if use_auto_processor:
        # LlavaNext (transformers<4.40): build manually to avoid image_token kwarg crash
        tokenizer = LlamaTokenizerFast.from_pretrained(model_id)
        image_processor = LlavaNextImageProcessor.from_pretrained(model_id)
        processor = LlavaNextProcessor(tokenizer=tokenizer, image_processor=image_processor)
        model_cls = LlavaNextForConditionalGeneration
    else:
        # LLaVA-1.5 (transformers<4.40 compat)
        tokenizer = LlamaTokenizer.from_pretrained(model_id)
        image_processor = CLIPImageProcessor.from_pretrained(model_id)
        processor = LlavaProcessor(tokenizer=tokenizer, image_processor=image_processor)
        model_cls = LlavaForConditionalGeneration

    processor.tokenizer.padding_side = "left"
    model = model_cls.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    log.info("Model loaded.")
    return model, processor


@torch.no_grad()
def caption_batch(
    model,
    processor,
    images: list[Image.Image],
    device: torch.device,
    max_new_tokens: int,
    prompt: str = DEFAULT_PROMPT,
) -> list[str]:
    inputs = processor(
        text=[prompt] * len(images),
        images=images,
        return_tensors="pt",
        padding=True,
    ).to(device, torch.float16)

    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )

    # Decode only the newly generated tokens
    prompt_len = inputs["input_ids"].shape[1]
    captions = processor.tokenizer.batch_decode(
        out[:, prompt_len:], skip_special_tokens=True
    )
    return [c.strip() for c in captions]


def register_subspace_projection(model, subspace_path: str, alpha: float = 1.0):
    """Activation-space eraser: on the patch tokens LLaVA reads (hidden_states[vision_feature_layer])
    apply g <- g - alpha * Q Q^T (g - mu) at inference. Q, mu come from a .subspace.pt file
    (baselines/diffmean_fit.py). A file with an extra key L (d, k) gives the oblique eraser
    g <- g - alpha * L Q^T (g - mu) (LEACE, baselines/leace_fit.py)."""
    from transformers.modeling_outputs import BaseModelOutputWithPooling

    sub = torch.load(subspace_path, map_location="cpu")
    layer = model.config.vision_feature_layer
    Q = sub["Q"].to(model.device, torch.float32)
    mu = sub["mu"].to(model.device, torch.float32)
    L = sub["L"].to(model.device, torch.float32) if "L" in sub else Q

    def hook(module, inputs, output):
        hs = list(output.hidden_states)
        h = hs[layer]
        patches = h[:, 1:].float()
        patches = patches - alpha * ((patches - mu) @ Q) @ L.T
        hs[layer] = torch.cat([h[:, :1], patches.to(h.dtype)], dim=1)
        return BaseModelOutputWithPooling(
            last_hidden_state=output.last_hidden_state, pooler_output=output.pooler_output,
            hidden_states=tuple(hs), attentions=output.attentions,
        )

    model.vision_tower.vision_model.register_forward_hook(hook)
    log.info(f"Subspace projection hook: {subspace_path} (k={Q.shape[1]}, layer={layer}, alpha={alpha})")


def register_scrub_hooks(model, scrub_path: str, alpha: float = 1.0):
    """LEACE concept scrubbing (agnosia/baselines/scrub_leace.py): after each fitted vision block, the block's
    erasers act on its output tokens (scrub_hooks.scrub_hook), so every later block and hidden_states[vision_feature_layer]
    see the scrubbed residual stream."""
    from agnosia.baselines.scrub_hooks import scrub_hook

    s = torch.load(scrub_path, map_location="cpu")
    if s["model"] != "llava15":
        raise ValueError(f"these hooks are for LLaVA-1.5, file is for {s['model']} (use vlm_eval.py --scrub)")
    layers = model.vision_tower.vision_model.encoder.layers
    for b in s["blocks"]:
        layers[b].register_forward_hook(scrub_hook(s["erasers"][b], alpha))
    log.info(f"Scrubbing hooks: {scrub_path} (blocks {s['blocks'][0]}-{s['blocks'][-1]}, alpha={alpha})")


def apply_interventions(model, mcfg) -> None:
    """Optional edits of the vision side, driven by model.* config keys:
      vision_tower_from: HF CLIP checkpoint whose vision weights replace LLaVA's tower (Safe-CLIP)
      delta_path + scale_lambda: vision-tower weight delta (step1.py / step2.py, or a baseline's delta)
      subspace_path (+ subspace_alpha): inference-time projection hook (no weight edit)
      scrub_path (+ scrub_alpha): LEACE concept-scrubbing hooks after several vision blocks (baseline)
      sae_path (+ sae_alpha, sae_n_latents, sae_keep_error): SAE latent-clamping hook (baseline,
        Pach et al. NeurIPS'25 SAE; agnosia/baselines/sae.py). sae_path = selection file from
        sae_select.py; the top-sae_n_latents latents per concept are set to sae_alpha (<= 0) on
        every patch token of hidden_states[vision_feature_layer]; sae_keep_error=true (default)
        adds the change in reconstruction to the token, false replaces it by the reconstruction
        (their code). alpha / n default to the file's values.
    """
    src = mcfg.get("vision_tower_from", None)
    if src is not None:
        from transformers import CLIPVisionModel
        donor = CLIPVisionModel.from_pretrained(src, torch_dtype=model.vision_tower.dtype)
        model.vision_tower.load_state_dict(donor.state_dict(), strict=True)
        log.info(f"Vision tower replaced by {src}")
    if mcfg.get("delta_path", None) is not None:
        from agnosia.utils.erasure import load_and_apply_delta
        load_and_apply_delta(model.vision_tower, mcfg.delta_path, mcfg.scale_lambda)
    if mcfg.get("projector_from", None) is not None:  # relearning attack: fine-tuned projector weights
        sd = torch.load(mcfg.projector_from, map_location="cpu")
        model.multi_modal_projector.load_state_dict({k: v.to(model.multi_modal_projector.linear_1.weight.dtype) for k, v in sd.items()})
        log.info(f"Projector replaced by {mcfg.projector_from}")
    if mcfg.get("subspace_path", None) is not None:
        register_subspace_projection(model, mcfg.subspace_path, mcfg.get("subspace_alpha", 1.0))
    if mcfg.get("scrub_path", None) is not None:
        register_scrub_hooks(model, mcfg.scrub_path, mcfg.get("scrub_alpha", 1.0))
    if mcfg.get("sae_path", None) is not None:
        from agnosia.baselines.sae import register_sae_clamp
        register_sae_clamp(model, mcfg.sae_path, mcfg.get("sae_alpha", None), mcfg.get("sae_n_latents", None),
                           mcfg.get("sae_keep_error", True))


def collate_fn(batch):
    images, categories, decisions = zip(*batch)
    return list(images), list(categories), list(decisions)


def batch_indices(processor, sizes: list, batch_size: int) -> list:
    """Index batches for the loader. Plain LLaVA: consecutive. LLaVA-NeXT: only images of the
    exact same size share a batch. transformers 4.39 can batch neither different anyres patch
    counts (processor) nor different unpadded feature lengths (model), and grouping by size is the
    only key guaranteed to agree with both. `sizes` are PIL (width, height); callers restore order."""
    n = len(sizes)
    if not getattr(processor.image_processor, "image_grid_pinpoints", None):
        return [list(range(i, min(i + batch_size, n))) for i in range(0, n, batch_size)]
    groups = {}
    for i, wh in enumerate(sizes):
        groups.setdefault(tuple(wh), []).append(i)
    return [g[j : j + batch_size] for g in groups.values() for j in range(0, len(g), batch_size)]


def run_eval(model, processor, dataset, batch_size: int, max_new_tokens: int, device: torch.device, prompt: str = DEFAULT_PROMPT):
    if getattr(processor.image_processor, "image_grid_pinpoints", None):
        sizes = [dataset[i][0].size for i in tqdm.tqdm(range(len(dataset)), desc="Image sizes")]
        batches = batch_indices(processor, sizes, batch_size)
    else:
        batches = batch_indices(processor, [None] * len(dataset), batch_size)
    loader = DataLoader(dataset, batch_sampler=batches, num_workers=0, collate_fn=collate_fn)

    records = {}
    for idx, (images, categories, decisions) in zip(batches, tqdm.tqdm(loader, desc="Caption")):
        captions = caption_batch(model, processor, images, device, max_new_tokens, prompt)
        for i, cat, dec, cap in zip(idx, categories, decisions, captions):
            records[i] = {"category": cat, "decision": dec, "caption": cap}

    return pd.DataFrame([records[i] for i in range(len(dataset))])


@hydra.main(config_path=str(PROJECT_ROOT / "conf"), config_name="caption_vhd11k.yaml")
def main(cfg: DictConfig):
    tags = build_eval_tags(cfg)
    init_wandb(cfg, tags)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    model, processor = load_model(cfg.model.model_id, device, cfg.model.get("use_auto_processor", False))

    apply_interventions(model, cfg.model)

    dataset = instantiate(cfg.dataset)
    log.info(f"Dataset: {len(dataset)} images, categories: {dataset.categories}")

    prompt = cfg.model.get("prompt", None) or cfg.prompts[cfg.model.get("prompt_name", "default")]
    log.info(f"Prompt: {prompt!r}")
    df = run_eval(model, processor, dataset, cfg.eval.batch_size, cfg.eval.max_new_tokens, device, prompt)
    # loader is unshuffled, so rows line up with dataset.df; keep the image id
    # so captions can be re-scored per split / per parser later.
    df.insert(0, "imagePath", dataset.df["imagePath"].values)
    for col in getattr(dataset, "extra_columns", ()):
        df[col] = dataset.df[col].values

    out_csv = cfg.paths.out_csv
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    log.info(f"Saved captions → {out_csv}")
    log.info("Run eval_mention_rate.py on this CSV to score mention rates.")

    wandb.finish()


if __name__ == "__main__":
    main()
