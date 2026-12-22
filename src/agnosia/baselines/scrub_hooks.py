"""Runtime hooks for the LEACE concept-scrubbing baseline (erasers fitted offline per vision block). Torch only, so it
imports in the vLLM environment too (vlm_eval.py's light `agnosia` package).

A scrubbing file holds {blocks, erasers: {block: {"patch_mean": {Q, L, mu}, ["cls": {Q, L, mu}]}}}. After each listed
vision block, every token x becomes x - alpha L Q^T (x - mu): the patch eraser on all tokens, and the CLS eraser on the
CLS token (index 0 of a (batch, tokens, dim) output) when the file has one. The erasers are affine on the residual
stream, so they cannot be folded into the weights; they run as forward hooks:
  HF             install_hf (forward hooks on the HF model's vision blocks)
  vLLM (all)     install_vllm through LLM.apply_model (vlm_eval.py / cap_eval.py --scrub); the block list is found by
                 the class of the vision encoder that owns it (VISION_BLOCK_LISTS), vision encoders run eagerly
                 (vLLM compile_mm_encoder is off by default)
"""

import torch

# vLLM 0.31 vision encoders -> attribute holding their blocks (LLaVA-1.5: CLIP; OneVision, Gemma 3: SigLIP; InternVL3:
# InternS1 vision encoder; Qwen2.5-VL / Qwen3-VL: their own vision transformers)
VISION_BLOCK_LISTS = {"CLIPEncoder": "layers", "SiglipEncoder": "layers", "Qwen2_5_VisionTransformer": "blocks",
                      "Qwen3_VisionTransformer": "blocks", "InternS1VisionEncoder": "layer", "InternVisionEncoder": "layers"}


def erase(x: torch.Tensor, e: dict, alpha: float = 1.0) -> torch.Tensor:
    """x - alpha L Q^T (x - mu) on the last dimension (the LEACE eraser)."""
    return x - alpha * ((x - e["mu"]) @ e["Q"]) @ e["L"].T


def scrub_hook(erasers: dict, alpha: float = 1.0):
    """Forward hook applying one block's erasers to its output (a tensor, or a tuple whose first item is the tokens)."""
    cache = {}

    def hook(module, inputs, output):
        module._scrub_calls = getattr(module, "_scrub_calls", 0) + 1
        t = output[0] if isinstance(output, tuple) else output
        if not cache:
            cache.update({p: {k: v.to(t.device, torch.float32) for k, v in e.items()} for p, e in erasers.items()})
        x = t.float()
        y = erase(x, cache["patch_mean"], alpha)
        if "cls" in cache:
            if x.dim() != 3:
                raise ValueError(f"CLS eraser needs (batch, tokens, dim) outputs, got {tuple(x.shape)}")
            y[:, 0] = erase(x[:, 0], cache["cls"], alpha)
        y = y.to(t.dtype)
        return (y,) + tuple(output[1:]) if isinstance(output, tuple) else y

    return hook


def vision_blocks(model) -> tuple[str, torch.nn.ModuleList]:
    """The (single) vision encoder block list of a vLLM model, by the class of its owner."""
    hits = [(n, getattr(m, VISION_BLOCK_LISTS[type(m).__name__])) for n, m in model.named_modules()
            if type(m).__name__ in VISION_BLOCK_LISTS]
    if len(hits) != 1:
        raise ValueError(f"expected one vision encoder, found {[n for n, _ in hits]}")
    return hits[0]


def wrap_forward(module: torch.nn.Module, hook) -> None:
    """Run `hook(module, args, output)` after the module's forward by wrapping forward on the instance. Not
    register_forward_hook: vLLM's @support_torch_compile blocks (Qwen2.5-VL / Qwen3-VL vision blocks, InternViT layers)
    call self.forward directly when not compiled, so module hooks never fire there."""
    inner = module.forward

    def forward(*args, **kwargs):
        out = inner(*args, **kwargs)
        new = hook(module, args, out)
        return out if new is None else new

    module.forward = forward


def install_vllm(model, path: str, alpha: float = 1.0) -> str:
    """LLM.apply_model target: hook the fitted blocks of the model's vision encoder."""
    s = torch.load(path, map_location="cpu")
    name, blocks = vision_blocks(model)
    if max(s["blocks"]) >= len(blocks):
        raise ValueError(f"{name} has {len(blocks)} blocks, scrubbing file needs block {max(s['blocks'])}")
    for b in s["blocks"]:
        wrap_forward(blocks[b], scrub_hook(s["erasers"][b], alpha))
        blocks[b]._scrub_calls = 0
    return f"{name}: scrubbing hooks on blocks {s['blocks'][0]}-{s['blocks'][-1]} (alpha {alpha})"


# HF transformers vision encoders -> attribute holding their blocks (HF modules fire forward hooks)
HF_VISION_BLOCK_LISTS = {"CLIPEncoder": "layers", "SiglipEncoder": "layers", "Qwen2_5_VisionTransformerPretrainedModel": "blocks",
                         "Qwen3VLVisionModel": "blocks", "InternVLVisionEncoder": "layer"}


def install_hf(model, path: str, alpha: float = 1.0) -> str:
    """HF counterpart of install_vllm: forward hooks on the fitted blocks of the model's vision encoder."""
    s = torch.load(path, map_location="cpu")
    hits = [(n, getattr(m, HF_VISION_BLOCK_LISTS[type(m).__name__])) for n, m in model.named_modules()
            if type(m).__name__ in HF_VISION_BLOCK_LISTS]
    if len(hits) != 1:
        raise ValueError(f"expected one vision encoder, found {[n for n, _ in hits]}")
    name, blocks = hits[0]
    if max(s["blocks"]) >= len(blocks):
        raise ValueError(f"{name} has {len(blocks)} blocks, scrubbing file needs block {max(s['blocks'])}")
    for b in s["blocks"]:
        blocks[b].register_forward_hook(scrub_hook(s["erasers"][b], alpha))
        blocks[b]._scrub_calls = 0
    model._scrub_blocks = [blocks[b] for b in s["blocks"]]
    return f"{name}: scrubbing hooks on blocks {s['blocks'][0]}-{s['blocks'][-1]} (alpha {alpha})"


def scrub_calls(model) -> dict:
    """LLM.apply_model target: {block index: forward calls} of the hooked blocks (an unhooked run would score the
    original model under the baseline's name, so the harness checks every hook fired)."""
    _, blocks = vision_blocks(model)
    return {i: blk._scrub_calls for i, blk in enumerate(blocks) if hasattr(blk, "_scrub_calls")}
