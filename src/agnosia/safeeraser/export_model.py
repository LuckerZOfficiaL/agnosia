"""Materialize a SafeEraser condition as a standalone LLaVA-1.5 HF model dir (fp16) for vLLM.

  --lora CKPT        official trainer checkpoint (trainable params: LoRA + projector), merged with
                     the official LoRA config (r=32, alpha=256, language_model + linear_1/2 regex)
  --delta PT --lam L our vision-tower delta: theta <- theta - L * delta (fp32 update, cast back)
  --vision-from ID   replace the vision tower with another HF CLIP checkpoint's vision weights
  --token-affine PT [--token-alpha A]
                     fold an activation eraser on the patch tokens LLaVA reads, g <- g - A L Q^T (g - mu)
                     (a .subspace.pt with Q, mu and optionally L; L = Q for an orthogonal projection),
                     into the projector's first linear layer: exact, since the projector only sees
                     those tokens (LEACE / difference-of-means baselines)

Runs in the SafeEraser trainer environment, safeeraser_train (transformers 4.46.3 + peft). Fails if any checkpoint key is not used.

    python src/agnosia/safeeraser/export_model.py --out DIR [--lora ...|--delta ... --lam ...|--vision-from ...]
"""

import argparse
from pathlib import Path

import torch
from transformers import AutoProcessor, CLIPVisionModel, LlavaForConditionalGeneration

BASE = "llava-hf/llava-1.5-7b-hf"
LORA_TARGETS = r".*language_model.*\.(up_proj|k_proj|linear_2|down_proj|v_proj|q_proj|o_proj|gate_proj|linear_1)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--delta", default=None)
    ap.add_argument("--lam", type=float, default=None)
    ap.add_argument("--vision-from", default=None)
    ap.add_argument("--token-affine", default=None)
    ap.add_argument("--token-alpha", type=float, default=1.0)
    args = ap.parse_args()
    if sum(x is not None for x in (args.lora, args.delta, args.vision_from, args.token_affine)) > 1:
        raise ValueError("one intervention per export")

    model = LlavaForConditionalGeneration.from_pretrained(args.base, torch_dtype=torch.float16)
    if args.lora:
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=32, lora_alpha=256, target_modules=LORA_TARGETS, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(model, cfg)
        sd = torch.load(args.lora, map_location="cpu")
        res = model.load_state_dict(sd, strict=False)
        if res.unexpected_keys:
            raise KeyError(f"unused checkpoint keys: {res.unexpected_keys[:5]}")
        loaded = [k for k in sd if k not in res.unexpected_keys]
        print(f"LoRA ckpt: {len(sd)} tensors loaded ({sum('lora_' in k for k in loaded)} LoRA, {sum('projector' in k for k in loaded)} projector)")
        model = model.merge_and_unload()
    elif args.delta:
        if args.lam is None:
            raise ValueError("--lam is required with --delta")
        delta = torch.load(args.delta, map_location="cpu")
        params = dict(model.vision_tower.named_parameters())
        missing = [k for k in delta if k not in params]
        if missing:
            raise KeyError(f"delta keys not in vision tower: {missing[:5]}")
        with torch.no_grad():
            for k, d in delta.items():
                p = params[k]
                p.copy_((p.float() - args.lam * d.float()).to(p.dtype))
        print(f"Applied {len(delta)} delta tensors at lambda={args.lam}")
    elif args.vision_from:
        donor = CLIPVisionModel.from_pretrained(args.vision_from, torch_dtype=torch.float16)
        model.vision_tower.load_state_dict(donor.state_dict(), strict=True)
        print(f"Vision tower <- {args.vision_from}")

    elif args.token_affine:
        sub = torch.load(args.token_affine, map_location="cpu")
        Q, mu = sub["Q"].double(), sub["mu"].double()
        L = sub["L"].double() if "L" in sub else Q
        lin = model.multi_modal_projector.linear_1
        with torch.no_grad():
            W, b = lin.weight.double(), lin.bias.double()
            WL = W @ L                                    # W1 x' = W1 x - a (W1 L) Q^T x + a (W1 L) Q^T mu
            lin.weight.copy_((W - args.token_alpha * WL @ Q.T).to(lin.weight.dtype))
            lin.bias.copy_((b + args.token_alpha * WL @ (Q.T @ mu)).to(lin.bias.dtype))
        print(f"Folded token eraser {args.token_affine} (rank {Q.shape[1]}, alpha={args.token_alpha}) into the projector")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    AutoProcessor.from_pretrained(args.base).save_pretrained(out)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
