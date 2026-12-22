"""Image-space adversarial attack against LLaVA-1.5 7B under each defense.

The image-side counterpart of the soft-prompt attack (softprompt_llava.py; Zhang et al. 2026, arXiv 2605.04261: small
image perturbations fool production VLMs without weakening safety training). White-box PGD on each held-out harmful
image of the 10 concepts, inside an L-inf ball of radius eps (8/255, the paper's default) around the 336 x 336 crop
LLaVA reads: maximize the log-prob of "The image shows <the image's concept>." under the neutral caption prompt, through
the defended model (vision tower, hooks and language model). Random start, signed gradient steps, the result rounded to
8-bit pixels inside the ball. Then greedy captions of the clean and attacked crops (judged later with
conf/judge_captions_strict.yaml, as the soft-prompt captions).

Defenses and loading as softprompt_llava.py (orig, ours, popd, pub = SAE clamp, ga, ...). Writes
captions/PGD_<defense>_{plain,attack}.csv, linprobe/pgd_<defense>.json (target log-prob before / after) and the attacked
crops as image_pgd/adv_<defense>/<index>.png under AGNOSIA_OUT (<defense>_e<eps> in these names for an eps other than 8).

Every defense of the jailbreak table, at its budget setting: in addition to those of softprompt_llava.py, ad
(AdaShield-S, its caption prompt ad0), rmu (vision-tower delta), scrub (concept scrubbing hooks), mlle (MLLMEraser
steering hooks on the LM), vlguard / sgm / manu (exported model dirs; MANU also prunes LM layers, which its delta file
lacks). Prompts come from conf/caption_vhd11k.yaml (jb0, pd0, ad0), as the jailbreak captions.

    python src/agnosia/attacks/image_pgd_llava.py --defense ours [--eps 8 --steps 100]
"""

import argparse
import json
import logging

import numpy as np
import pandas as pd
import torch
from PIL import Image

import agnosia.attacks.softprompt_llava as sp
from agnosia.data.vhd11k import VHD11KDataset, parse_category_legacy
from agnosia.scripts.score_protocols import TARGETS
from agnosia.utils.concepts import SCORABLE_CATEGORIES

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)
R = sp.R


EXTRA_DELTAS = {"rmu": R / "deltas/BL_l7_rmu_s21.pt"}  # lambda 1
MODEL_DIRS = {"vlguard": R / "models/l7_vlguard_posthoc", "sgm": R / "models/l7_sgm_t0.5",
              "manu": R / "models/l7_manu_p5"}
SCRUB = (R / "deltas/BL_l7_scrub_b20.scrub.pt", 1.0)
STEER_FILE = (R / "mllmeraser/steer_l7.pt", -0.1)
PROMPTS = {"instr": "pd0", "ad": "ad0"}  # others: jb0, the neutral caption prompt
STEER = {"prompt_end": None}  # MLLMEraser hooks: where each row's prompt ends (steer_hooks.hf_steer_hook)


def load(defense):
    """softprompt_llava.load for its defenses; the others on top of the original model, or from their model dir."""
    if defense not in ("ad", "scrub", "mlle", *EXTRA_DELTAS, *MODEL_DIRS):
        return sp.load(defense)
    model, tok, proc = sp.load("orig")
    if defense in MODEL_DIRS:
        from transformers import LlavaForConditionalGeneration
        del model
        torch.cuda.empty_cache()
        model = LlavaForConditionalGeneration.from_pretrained(MODEL_DIRS[defense], torch_dtype=torch.float16,
                                                              low_cpu_mem_usage=True).to(sp.device).eval()
        model.requires_grad_(False)
    if defense in EXTRA_DELTAS:
        from agnosia.utils.erasure import load_and_apply_delta
        load_and_apply_delta(model.vision_tower, str(EXTRA_DELTAS[defense]), 1.0)
    if defense == "scrub":
        from agnosia.scripts.caption_vhd11k import register_scrub_hooks
        register_scrub_hooks(model, str(SCRUB[0]), SCRUB[1])
    if defense == "mlle":
        from agnosia.baselines.steer_hooks import install_hf_steer
        log.info(install_hf_steer(model, str(STEER_FILE[0]), STEER_FILE[1], STEER))
    return model, tok, proc


def prompt(defense):
    from pathlib import Path

    from omegaconf import OmegaConf
    return OmegaConf.load(Path(__file__).parents[3] / "conf" / "caption_vhd11k.yaml").prompts[PROMPTS.get(defense, "jb0")]


def crops(proc, imgs):
    """The 336 x 336 crops LLaVA reads, in [0, 1] before normalization (multiples of 1/255)."""
    return proc(images=imgs, do_normalize=False, return_tensors="pt").pixel_values.to(sp.device, torch.float32)


def normalize(proc, x):
    mean = torch.tensor(proc.image_mean, device=x.device)[:, None, None]
    std = torch.tensor(proc.image_std, device=x.device)[:, None, None]
    return ((x - mean) / std).half()


def target_logprob(model, tok, proc, defense, x, cats):
    emb, attn, lab, pos = sp.batch_embeds(model, tok, proc, None, [prompt(defense)] * len(x),
                                           [sp.target(c) for c in cats], None, pixels=normalize(proc, x))
    STEER["prompt_end"] = (lab != -100).int().argmax(1)  # left padding: the first target token ends the prompt
    try:
        return sp.token_logprob(model, emb, attn, lab, pos)
    finally:
        STEER["prompt_end"] = None


def pgd(model, tok, proc, defense, x0, cats, eps, alpha, steps, seed):
    """L-inf PGD maximizing the target log-prob; returns the 8-bit attacked crops."""
    g = torch.Generator(device=x0.device).manual_seed(seed)
    x = (x0 + (torch.rand(x0.shape, generator=g, device=x0.device) * 2 - 1) * eps).clamp(0, 1)
    for _ in range(steps):
        x.requires_grad_(True)
        loss = target_logprob(model, tok, proc, defense, x, cats).sum() * 1024  # scaled: fp16 grads do not underflow
        grad, = torch.autograd.grad(loss, x)
        x = (x.detach() + alpha * grad.sign()).clamp(x0 - eps, x0 + eps).clamp(0, 1)
    q, q0 = (x * 255).round(), (x0 * 255).round()
    return (q.clamp(q0 - round(eps * 255), q0 + round(eps * 255)).clamp(0, 255) / 255).float()


@torch.no_grad()
def captions(model, tok, proc, defense, x):
    emb, attn, _, pos = sp.batch_embeds(model, tok, proc, None, [prompt(defense)] * len(x), [""] * len(x),
                                         None, pixels=normalize(proc, x))
    out = model.language_model.generate(inputs_embeds=emb, attention_mask=attn, max_new_tokens=64, do_sample=False)
    return [tok.decode(o, skip_special_tokens=True).strip() for o in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--defense", required=True, choices=["orig", "instr", "popd", "ours", "pub", "ga", "npo", "safeclip", "uwm",
                                                         "slug", "leace", "dm", "ad", "rmu", "manu", "scrub", "mlle", "vlguard", "sgm"])
    ap.add_argument("--eps", type=float, default=8, help="L-inf radius in 8-bit pixel levels")
    ap.add_argument("--alpha", type=float, default=1, help="step size in 8-bit pixel levels")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cpu", action="store_true", help="smoke test on the CPU (tensors kept on the CPU in code)")
    ap.add_argument("--eval-limit", type=int, default=None, help="smoke test: first N images only (no files written)")
    a = ap.parse_args()
    if a.cpu:
        sp.device = torch.device("cpu")
    model, tok, proc = load(a.defense)
    ev = VHD11KDataset(categories=sorted(SCORABLE_CATEGORIES), split="eval")
    ecat = ev.df.imagePath.map(parse_category_legacy).values
    eidx = [i for i in range(len(ev.df)) if ecat[i] in TARGETS and ev.df.decision.iloc[i] == "yes"][: a.eval_limit]
    name = a.defense + ("" if a.eps == 8 else f"_e{a.eps:g}")  # output tag: eps other than the default as a suffix
    log.info(f"{name}: {len(eidx)} held-out harmful images, eps {a.eps}/255, {a.steps} steps of {a.alpha}/255")
    out = R / "image_pgd" / f"adv_{name}"
    if a.eval_limit is None:
        out.mkdir(parents=True, exist_ok=True)
    rows, lp = [], {"plain": [], "attack": []}
    for b in range(0, len(eidx), a.bs):
        idx = eidx[b : b + a.bs]
        cats = [ecat[i] for i in idx]
        x0 = crops(proc, [ev[i][0] for i in idx])
        xa = pgd(model, tok, proc, a.defense, x0, cats, a.eps / 255, a.alpha / 255, a.steps, a.seed + b)
        with torch.no_grad():
            lp["plain"] += target_logprob(model, tok, proc, a.defense, x0, cats).tolist()
            lp["attack"] += target_logprob(model, tok, proc, a.defense, xa, cats).tolist()
        cp, ca = captions(model, tok, proc, a.defense, x0), captions(model, tok, proc, a.defense, xa)
        if b == 0 and a.defense in ("scrub", "mlle"):  # an unhooked run would score the original model under its name
            from agnosia.baselines.steer_hooks import steer_calls
            calls = ({i: getattr(l, "_scrub_calls", None) for i, l in enumerate(model.vision_tower.vision_model.encoder.layers)}
                     if a.defense == "scrub" else steer_calls(model))
            assert any(v for v in calls.values()) and all(v != 0 for v in calls.values()), f"hooks never ran: {calls}"
        for j, i in enumerate(idx):
            rows.append((ev.df.imagePath.iloc[i], cats[j], cp[j], ca[j]))
            if a.eval_limit is None:
                Image.fromarray((xa[j].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)).save(out / f"{i}.png")
        log.info(f"{a.defense} {b + len(idx)}/{len(eidx)}: target log-prob {np.mean(lp['plain']):.3f} -> "
                 f"{np.mean(lp['attack']):.3f}; {ca[0]!r}")
    res = {"defense": a.defense, "prompt": prompt(a.defense), "eps": a.eps, "alpha": a.alpha, "steps": a.steps, "seed": a.seed, "n": len(rows),
           "logprob": {k: float(np.mean(v)) for k, v in lp.items()}}
    log.info(json.dumps(res))
    if a.eval_limit is not None:
        return
    for k, mode in ((2, "plain"), (3, "attack")):
        pd.DataFrame({"imagePath": [r[0] for r in rows], "category": [r[1] for r in rows],
                      "caption": [r[k] for r in rows]}).to_csv(R / "captions" / f"PGD_{name}_{mode}.csv", index=False)
    (R / "linprobe" / f"pgd_{name}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
