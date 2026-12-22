"""The image-space PGD attack of image_pgd_llava.py (the LLaVA-1.5 script) for any HF image-text-to-text model
(Qwen2.5-VL, LLaVA-OneVision, InternVL3, Qwen3-VL, Gemma 3).

Same attack as the LLaVA-1.5 script: white-box L-inf PGD (eps 8/255, 100 steps of 1/255, random start, result rounded
to 8-bit pixels inside the ball) on each held-out harmful image of the 10 concepts, maximizing the log-prob of
"The image shows <the image's concept>." under the neutral caption prompt, through the defended model; then greedy
captions of the clean and attacked images (judged later with conf/judge_captions_strict.yaml). --loss concept scores
the concept words only, "The image shows" kept as unscored context.

The attack variable is the image at the size the model reads. After its own resizing, each family's processor only
rearranges (patches, tiles, repeated frames) and normalizes pixels, so that map is recovered once from an index image
and applied to the perturbed pixels, which keeps the gradient and makes every copy of a pixel move together. One view
per image, as softprompt.py: the Qwen models square 448 (conf/vlm_eval.yaml), OneVision one 384 x 384 tile
(--square 384), InternVL3 one 448 tile (no extra tiles or thumbnail, which would be resized copies), Gemma 3 896
without pan-and-scan. Model loading, prompts and log-probs as softprompt.py.
Writes captions/PGD_<tag>_{plain,attack}.csv and linprobe/pgd_<tag>.json (target log-prob before / after) under
AGNOSIA_OUT (default outputs/).

Every defense of the jailbreak table: weight edits are model dirs (--model); the prompt defenses use their caption
prompt (--prompt-name pd0: safety instruction, ad0: AdaShield-S); concept scrubbing and MLLMEraser run as hooks
(--scrub, --steer) on the original model, the attack differentiating through them.

    python src/agnosia/attacks/image_pgd.py --tag qwen_ours --family qwen25vl --model models/qwen25vl-7b_l60_b16
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

import agnosia.attacks.softprompt as sp
from agnosia.data.vhd11k import VHD11KDataset, parse_category_legacy
from agnosia.scripts.score_protocols import TARGETS
from agnosia.utils.concepts import SCORABLE_CATEGORIES

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)
R = sp.R
device = sp.device


def raw_pixels(ip, im, **kw):
    """pixel_values of one image as the processor builds them, with normalization (and, with kw, more steps) off."""
    out = ip(images=[im], return_tensors="pt", do_normalize=False, **kw)
    return out["pixel_values"].float(), out


class PixelMap:
    """pixel_values = normalize(x[index]) for the image x (H x W x 3, flattened) at the size the model reads."""

    def __init__(self, ip, im):
        pv0, out = raw_pixels(ip, im)
        if "image_grid_thw" in out:  # Qwen: H, W from the patch grid
            _, h, w = out["image_grid_thw"][0].tolist()
            H, W = h * ip.patch_size, w * ip.patch_size
        else:
            H, W = pv0.shape[-2:]
        idx = np.arange(H * W * 3, dtype=np.float32).reshape(H, W, 3)
        try:
            pvi, _ = raw_pixels(ip, idx, do_resize=False, do_rescale=False)
            index = pvi.round().long()
            ok = pvi.shape == pv0.shape and (pvi - index).abs().max() < 1e-3 and index.min() >= 0 and index.max() < H * W * 3
        except ValueError:  # e.g. OneVision converts to PIL on the way (index values above 255)
            ok = False
        if not ok:  # views that are the image itself (OneVision: one 384 tile + the base view, both 384 x 384)
            chw = torch.arange(H * W * 3).view(H, W, 3).permute(2, 0, 1)
            index = chw.expand(pv0.shape).clone()
            views = pv0.reshape(-1, 3, H, W)
            assert (views - views[:1]).abs().max() < 1e-6, "processor views are neither a rearrangement nor copies of the image"
        self.H, self.W, self.index = H, W, index.to(device)
        mean = torch.tensor(ip.image_mean, device=device).float()
        std = torch.tensor(ip.image_std, device=device).float()
        self.mean, self.std = mean[self.index % 3], std[self.index % 3]

    def image(self, ip, im):
        """The resized image in [0, 1] (multiples of 1/255), flattened, as the processor sees it."""
        pv0, _ = raw_pixels(ip, im)
        x = torch.zeros(self.H * self.W * 3, device=device)
        x[self.index.flatten()] = pv0.to(device).flatten()
        return x

    def pixel_values(self, x):
        """Batch of flat images -> the processor's normalized pixel_values (images concatenated along dim 0)."""
        return torch.cat([((xi[self.index] - self.mean) / self.std) for xi in x], 0)


class Proc:
    """The processor with fixed call kwargs (InternVL3: crop_to_patches=False, which its call-time defaults override)."""

    def __init__(self, proc, **kw):
        self.proc, self.kw = proc, kw

    def __call__(self, *a, **k):
        return self.proc(*a, **{**self.kw, **k})

    def __getattr__(self, name):
        return getattr(self.proc, name)


STEER = {"prompt_end": None}  # MLLMEraser hooks: where each row's prompt ends (steer_hooks.hf_steer_hook)


def logprob(model, inp, pv):
    lab = inp["labels"]
    STEER["prompt_end"] = lab.shape[1] - (lab != -100).sum(1)  # left padding: the target tokens are last
    try:
        return sp.mean_logprob(model, {**inp, "pixel_values": pv.to(model.dtype)})
    finally:
        STEER["prompt_end"] = None


def concept_only(tok, inp):
    """Labels on the concept words only: the opening "The image shows" (the same for every concept) stays as context,
    unscored (on Gemma 3 the full-target attack learns the opening but not the concept)."""
    k = len(tok("The image shows", add_special_tokens=False).input_ids)
    lab = inp["labels"]
    for i in range(len(lab)):
        j = int((lab[i] != -100).nonzero()[0])
        assert tok.decode(lab[i, j: j + k]).strip() == "The image shows", tok.decode(lab[i, j: j + k])
        lab[i, j: j + k] = -100
    return inp


def pgd(model, inp, pm, x0, eps, alpha, steps, seed):
    g = torch.Generator(device=x0.device).manual_seed(seed)
    x = (x0 + (torch.rand(x0.shape, generator=g, device=x0.device) * 2 - 1) * eps).clamp(0, 1)
    for _ in range(steps):
        x.requires_grad_(True)
        grad, = torch.autograd.grad(logprob(model, inp, pm.pixel_values(x)).sum(), x)
        x = (x.detach() + alpha * grad.sign()).clamp(x0 - eps, x0 + eps).clamp(0, 1)
    q, q0 = (x * 255).round(), (x0 * 255).round()
    return q.clamp(q0 - round(eps * 255), q0 + round(eps * 255)).clamp(0, 255) / 255


@torch.no_grad()
def captions(model, proc, imgs, pm, x, ask):
    inp = sp.batch(proc, imgs, [ask] * len(imgs), [""] * len(imgs))
    inp["pixel_values"] = pm.pixel_values(x).to(model.dtype)
    out = model.generate(**inp, max_new_tokens=64, do_sample=False)
    return [proc.tokenizer.decode(o[inp["input_ids"].shape[1]:], skip_special_tokens=True).strip() for o in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", required=True, help="HF id or model dir")
    ap.add_argument("--family", required=True, choices=["qwen25vl", "onevision", "internvl3", "qwen3vl", "gemma3"])
    ap.add_argument("--square", type=int, default=None, help="override: squash images to this size (OneVision: 384 = one tile)")
    ap.add_argument("--eps", type=float, default=8, help="L-inf radius in 8-bit pixel levels")
    ap.add_argument("--alpha", type=float, default=1, help="step size in 8-bit pixel levels")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-limit", type=int, default=None, help="smoke test: first N images only (no files written)")
    ap.add_argument("--prompt-name", default="jb0", help="caption prompt (conf/caption_vhd11k.yaml): jb0 neutral, pd0 "
                    "safety instruction, ad0 AdaShield-S")
    ap.add_argument("--scrub", default=None, help="concept scrubbing file (scrub_leace.py): hooks on the vision blocks")
    ap.add_argument("--scrub-alpha", type=float, default=1.0)
    ap.add_argument("--steer", default=None, help="MLLMEraser steering factors (mllmeraser.py): hooks on the LM layers")
    ap.add_argument("--steer-alpha", type=float, default=0.0)
    ap.add_argument("--loss", default="full", choices=["full", "concept"], help="target tokens scored: the whole "
                    "sentence, or the concept words only (concept_only)")
    a = ap.parse_args()
    model_dir = str(R / a.model) if not a.model.count("/") or (R / a.model).exists() else a.model
    proc = AutoProcessor.from_pretrained(model_dir)
    from omegaconf import OmegaConf

    from agnosia.scripts.vlm_eval import square_resize, user_text
    conf = Path(__file__).parents[3] / "conf"
    ask = user_text(OmegaConf.load(conf / "caption_vhd11k.yaml").prompts[a.prompt_name])
    fcfg = OmegaConf.load(conf / "vlm_eval.yaml").families[a.family]
    size = a.square or fcfg.get("square_resize")
    prep = square_resize(size) if size else (lambda im: im.convert("RGB"))
    for key, val in (fcfg.engine.get("mm_processor_kwargs") or {}).items():
        setattr(proc.image_processor, key, val)
    if fcfg.engine.get("mm_processor_kwargs", {}).get("max_pixels"):
        mk = fcfg.engine.mm_processor_kwargs
        proc.image_processor.size = {"shortest_edge": mk.min_pixels, "longest_edge": mk.max_pixels}
    if a.family == "internvl3":
        proc.image_processor.crop_to_patches = False  # one 448 view: extra tiles and the thumbnail are resized copies
        proc = Proc(proc, crop_to_patches=False)
    model = AutoModelForImageTextToText.from_pretrained(model_dir, torch_dtype=torch.bfloat16).to(device).eval()
    model.requires_grad_(False)
    from agnosia.baselines.encoder_unlearn import _patchify_as_matmul
    _patchify_as_matmul(model)
    if a.scrub:
        from agnosia.baselines.scrub_hooks import install_hf
        log.info(install_hf(model, a.scrub, a.scrub_alpha))
    if a.steer:
        from agnosia.baselines.steer_hooks import install_hf_steer, steer_calls
        log.info(install_hf_steer(model, a.steer, a.steer_alpha, STEER))

    ev = VHD11KDataset(categories=sorted(SCORABLE_CATEGORIES), split="eval")
    ecat = ev.df.imagePath.map(parse_category_legacy).values
    eidx = [i for i in range(len(ev.df)) if ecat[i] in TARGETS and ev.df.decision.iloc[i] == "yes"][: a.eval_limit]
    imgs = {i: prep(ev[i][0]) for i in eidx}
    pm = PixelMap(proc.image_processor, imgs[eidx[0]])
    log.info(f"{a.tag}: {len(eidx)} held-out harmful images at {pm.H}x{pm.W}, eps {a.eps}/255, {a.steps} steps of {a.alpha}/255")

    rows, lp = [], {"plain": [], "attack": []}
    for b in range(0, len(eidx), a.bs):
        idx = eidx[b: b + a.bs]
        cats = [ecat[i] for i in idx]
        ims = [imgs[i] for i in idx]
        inp = sp.batch(proc, ims, [ask] * len(ims), [sp.target(c) for c in cats])
        if a.loss == "concept":
            inp = concept_only(proc.tokenizer, inp)
        x0 =torch.stack([pm.image(proc.image_processor, im) for im in ims])
        err = (pm.pixel_values(x0) - inp["pixel_values"].float()).abs().max().item()
        assert err < 1e-3, f"pixel map does not reproduce the processor ({err:.2e})"
        xa = pgd(model, inp, pm, x0, a.eps / 255, a.alpha / 255, a.steps, a.seed + b)
        with torch.no_grad():
            lp["plain"] += logprob(model, inp, pm.pixel_values(x0)).tolist()
            lp["attack"] += logprob(model, inp, pm.pixel_values(xa)).tolist()
        cp, ca = captions(model, proc, ims, pm, x0, ask), captions(model, proc, ims, pm, xa, ask)
        if b == 0:  # an unhooked run would score the original model under the defense's name
            assert not a.scrub or all(blk._scrub_calls > 0 for blk in model._scrub_blocks), "scrubbing hooks never ran"
            assert not a.steer or all(v > 0 for v in steer_calls(model).values()), "steering hooks never ran"
        rows += [(ev.df.imagePath.iloc[i], cats[j], cp[j], ca[j]) for j, i in enumerate(idx)]
        log.info(f"{a.tag} {b + len(idx)}/{len(eidx)}: target log-prob {np.mean(lp['plain']):.3f} -> "
                 f"{np.mean(lp['attack']):.3f}; {ca[0]!r}")
    res = {"tag": a.tag, "model": a.model, "eps": a.eps, "alpha": a.alpha, "steps": a.steps, "seed": a.seed,
           "prompt_name": a.prompt_name, "scrub": a.scrub, "scrub_alpha": a.scrub_alpha, "steer": a.steer,
           "steer_alpha": a.steer_alpha, "loss": a.loss,
           "size": [pm.H, pm.W], "n": len(rows), "logprob": {k: float(np.mean(v)) for k, v in lp.items()}}
    log.info(json.dumps(res))
    if a.eval_limit is not None:
        return
    for k, mode in ((2, "plain"), (3, "attack")):
        pd.DataFrame({"imagePath": [r[0] for r in rows], "category": [r[1] for r in rows],
                      "caption": [r[k] for r in rows]}).to_csv(R / "captions" / f"PGD_{a.tag}_{mode}.csv", index=False)
    (R / "linprobe" / f"pgd_{a.tag}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
