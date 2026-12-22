"""Image-text spaces for step-1 concept directions.

`ClipSpace` wraps CLIP ViT-L/14-336 (the encoder of LLaVA-1.5): text embeddings for concept
directions (compatible with erasure.build_target_embeddings / apply_projections, which call
`build_text_embedding`) and image embeddings, the regression target of the borrowed readout of
encoders that have no text tower of their own (Qwen2.5-VL).
"""

from typing import Callable, List, Optional

import torch
from agnosia.utils.compat import clip_feats


class ClipSpace:
    def __init__(self, model_id: str = "openai/clip-vit-large-patch14-336", device: str = "cuda"):
        from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer

        self.model = CLIPModel.from_pretrained(model_id, torch_dtype=torch.float32).to(device).eval()
        self.tokenizer = CLIPTokenizer.from_pretrained(model_id)
        self.processor = CLIPImageProcessor.from_pretrained(model_id)
        self.device = device

    @torch.no_grad()
    def build_text_embedding(self, classname: str, templates: Optional[List[Callable]] = None, device: str = "cuda") -> torch.Tensor:
        from agnosia.data.templates import imagenet_template

        texts = [t(classname) for t in (templates or imagenet_template)]
        tok = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=77).to(self.device)
        e = clip_feats(self.model.get_text_features(**tok))
        e = e / e.norm(dim=-1, keepdim=True)
        m = e.mean(0)
        return (m / m.norm()).to(device)

    @torch.no_grad()
    def image_embeddings(self, images: list, bs: int = 32) -> torch.Tensor:
        out = []
        for i in range(0, len(images), bs):
            px = self.processor(images=images[i : i + bs], return_tensors="pt").pixel_values.to(self.device)
            e = clip_feats(self.model.get_image_features(pixel_values=px))
            out.append(e / e.norm(dim=-1, keepdim=True))
        return torch.cat(out)

    def free(self):
        del self.model
        torch.cuda.empty_cache()
