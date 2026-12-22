"""Transfer the LLaVA-1.5-7B baselines unchanged to LLaVA-1.5-13B, as slim exports for vLLM.

The 13B checkpoint's vision tower is bit-identical to the 7B one, so every encoder-side baseline
fitted on 7B applies to 13B as is, at its 7B dev-rule strength:
  l13_safeclip       tower replaced by aimagelab/safeclip_vit-l_14_336 (as caption_vhd11k vision_tower_from)
  l13_uwm_s0970      deltas/BL_uwm_s0970.pt at lambda 1
  l13_slug_l0.06     deltas/BL_slug_vhd10.pt at lambda 0.06
  l13_leace_a0.5     LEACE eraser (deltas/BL_leace.subspace.pt, alpha 0.5) and
  l13_diffmean_a0.5  difference-of-means projection (deltas/BL_diffmean.subspace.pt, alpha 0.5):
                     the 7B runs applied g <- g - alpha L Q^T (g - mu) to the patch tokens of
                     hidden_states[-2] (caption_vhd11k.register_subspace_projection); the projector's
                     first linear layer is the only reader of those tokens, so the eraser is folded
                     into the 13B projector exactly as leace_vlm.py export does (fp64, cast to fp16).
SAE clamping (sae_n32_a-0.5) is an inference hook vLLM cannot apply and is not transferred.
Reads the 7B artifacts from <results>/deltas and writes <results>/models/l13_* (<results> = AGNOSIA_OUT, default outputs/).

    python src/agnosia/baselines/transfer_llava13b.py
"""

import os
from pathlib import Path

import torch

from agnosia.models.slim import base_dir, export_delta, read, weight_map, write_slim

D = Path(os.environ.get("AGNOSIA_OUT", "outputs"))  # results root
BASE = "llava-hf/llava-1.5-13b-hf"
OUT = D / "models"


def fold_eraser(sub_path: Path, alpha: float, out: Path):
    s = torch.load(sub_path, map_location="cpu")
    Q, mu = s["Q"].double(), s["mu"].double()
    L = s["L"].double() if "L" in s else Q
    src = base_dir(BASE)
    keys = ["multi_modal_projector.linear_1.weight", "multi_modal_projector.linear_1.bias"]
    cur = read(src, weight_map(src), keys)
    W, b = cur[keys[0]].double(), cur[keys[1]].double()
    WL = W @ L
    write_slim(BASE, {keys[0]: (W - alpha * WL @ Q.T).to(cur[keys[0]].dtype),
                      keys[1]: (b + alpha * WL @ (Q.T @ mu)).to(cur[keys[1]].dtype)}, str(out))
    print(f"folded {sub_path.name} (alpha {alpha}) into the 13B projector -> {out}")


def main():
    from transformers import CLIPVisionModel

    if not (OUT / "l13_safeclip/config.json").exists():
        donor = CLIPVisionModel.from_pretrained("aimagelab/safeclip_vit-l_14_336", torch_dtype=torch.float16).state_dict()
        write_slim(BASE, {f"vision_tower.{k}": v for k, v in donor.items()}, str(OUT / "l13_safeclip"))
        print("Safe-CLIP tower -> l13_safeclip")
    for c, delta, lam in [("l13_uwm_s0970", "BL_uwm_s0970.pt", 1.0), ("l13_slug_l0.06", "BL_slug_vhd10.pt", 0.06)]:
        if not (OUT / c / "config.json").exists():
            export_delta(BASE, "vision_tower.", str(D / "deltas" / delta), lam, str(OUT / c))
    for c, sub, a in [("l13_leace_a0.5", "BL_leace.subspace.pt", 0.5), ("l13_diffmean_a0.5", "BL_diffmean.subspace.pt", 0.5)]:
        if not (OUT / c / "config.json").exists():
            fold_eraser(D / "deltas" / sub, a, OUT / c)


if __name__ == "__main__":
    main()
