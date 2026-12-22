"""
Wrapper of the CLIP vision tower of a LLaVA model, used by the LLaVA-1.5 baselines that fit on the
vision tower (uwm.py, leace_fit.py, sae_select.py, diffmean_fit.py).

LLaVAVisionEncoder exposes:
  - forward(images) → (B, d) L2-normalized CLIP embeddings
  - val_preprocess   → torchvision-compatible transform
  - build_text_embedding(classname, templates) → (d,) normalized text embedding
It is hydra-instantiable via _target_.
"""

import logging
from typing import Callable, List, Optional

import torch
import torch.nn as nn

from agnosia.utils.compat import clip_feats

pylogger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# LLaVA Vision Encoder (HF transformers based)
# ---------------------------------------------------------------------------


class LLaVAVisionEncoder(nn.Module):
    """
    Extracts and wraps the CLIP vision tower from a LLaVA model.

    Hydra config example::

        encoder:
          _target_: agnosia.utils.encoders.LLaVAVisionEncoder
          model_id: llava-hf/llava-1.5-7b-hf
          clip_model_hf: openai/clip-vit-large-patch14-336
    """

    def __init__(
        self,
        model_id: str = "llava-hf/llava-1.5-7b-hf",
        clip_model_hf: str = "openai/clip-vit-large-patch14-336",
    ):
        super().__init__()
        from transformers import (
            AutoConfig,
            CLIPImageProcessor,
            CLIPModel,
            CLIPTokenizer,
            LlavaForConditionalGeneration,
            LlavaNextForConditionalGeneration,
        )

        pylogger.info(f"Loading LLaVA: {model_id}")
        is_next = AutoConfig.from_pretrained(model_id).model_type == "llava_next"
        llava_cls = LlavaNextForConditionalGeneration if is_next else LlavaForConditionalGeneration
        # LLaVA-NeXT's anyres processor still loads as a plain 336px CLIP processor here,
        # i.e. erasure sees the base (resized + center-cropped) view only.
        self._llava = llava_cls.from_pretrained(
            model_id, torch_dtype=torch.float32, low_cpu_mem_usage=True,
        )
        self._llava.eval()

        # Extract vision tower (CLIPVisionModel)
        self.vision_tower = self._llava.vision_tower
        self._image_processor = CLIPImageProcessor.from_pretrained(model_id)

        # Separate CLIP model for text embeddings (HF-based, proxy-friendly)
        pylogger.info(f"Loading CLIP text model: {clip_model_hf}")
        self._clip_model = CLIPModel.from_pretrained(clip_model_hf)
        self._clip_model.eval()
        self._clip_tokenizer = CLIPTokenizer.from_pretrained(clip_model_hf)

        # Visual projection (1024 → 768) registered on vision_tower
        visual_proj_weight = self._clip_model.visual_projection.weight.detach().clone()
        self.vision_tower.register_buffer("_visual_proj_weight", visual_proj_weight)
        pylogger.info(f"Visual projection: {visual_proj_weight.shape}")

    # -- interface ---------------------------------------------------------

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        out = self.vision_tower.vision_model(pixel_values)
        cls = out.last_hidden_state[:, 0]
        cls = self.vision_tower.vision_model.post_layernorm(cls)
        projected = cls @ self.vision_tower._visual_proj_weight.T
        return projected / projected.norm(dim=-1, keepdim=True)

    @property
    def val_preprocess(self) -> Callable:
        proc = self._image_processor

        def preprocess(img):
            return proc(images=img, return_tensors="pt").pixel_values[0]

        return preprocess

    @property
    def train_preprocess(self) -> Callable:
        return self.val_preprocess

    def build_text_embedding(
        self,
        classname: str,
        templates: Optional[List[Callable]] = None,
        device: str = "cuda",
    ) -> torch.Tensor:
        """Return (d,) normalized text embedding using HF CLIP text encoder."""
        from agnosia.data.templates import imagenet_template

        if templates is None:
            templates = imagenet_template

        self._clip_model.eval()
        self._clip_model.to(device)

        with torch.no_grad():
            texts = [t(classname) for t in templates]
            tokens = self._clip_tokenizer(
                texts, return_tensors="pt", padding=True, truncation=True, max_length=77,
            ).to(device)
            embs = clip_feats(self._clip_model.get_text_features(**tokens))
            embs = embs / embs.norm(dim=-1, keepdim=True)
            mean_emb = embs.mean(dim=0)
            mean_emb = mean_emb / mean_emb.norm()

        return mean_emb

    @property
    def erasure_module(self) -> nn.Module:
        """Module to pass to build_primal_frozen_split / compute_erasure_delta."""
        return self.vision_tower

    @staticmethod
    def erasure_forward(vision_tower, pixel_values: torch.Tensor) -> torch.Tensor:
        """Forward for use with forward_override on vision_tower during CG.

        Signature: (self=vision_tower, pixel_values), bound via MethodType.
        """
        out = vision_tower.vision_model(pixel_values)
        cls = out.last_hidden_state[:, 0]
        cls = vision_tower.vision_model.post_layernorm(cls)
        projected = cls @ vision_tower._visual_proj_weight.T
        return projected / projected.norm(dim=-1, keepdim=True)

    def save_pretrained(self, path: str):
        """Save patched LLaVA + image processor."""
        self._llava.save_pretrained(path)
        self._image_processor.save_pretrained(path)
        pylogger.info(f"Saved patched LLaVA → {path}")

    def free_text_model(self):
        """Free CLIP text model VRAM after embeddings are built."""
        del self._clip_model
        self._clip_model = None
        torch.cuda.empty_cache()
        pylogger.info("Freed CLIP text model VRAM")
