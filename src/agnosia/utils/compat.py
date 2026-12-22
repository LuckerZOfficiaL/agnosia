"""Small transformers 4.x / 5.x compatibility helpers (the InternVL3, Qwen3-VL and Gemma 3 adapters use transformers 5)."""


def clip_feats(out):
    """CLIPModel.get_{image,text}_features: a tensor in transformers 4.x, a BaseModelOutputWithPooling
    whose pooler_output holds the same projected embedding in 5.x."""
    return out.pooler_output if hasattr(out, "pooler_output") else out
