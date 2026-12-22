"""LLaVA-1.5 (CLIP ViT-L/14-336) adapter: the reference implementation of VisionAdapter.

LLaVA reads the patch tokens of hidden_states[-2] (output of block 22), CLS dropped; deltas are
keyed by vision_tower parameter names.
"""

import torch

from agnosia.models.adapter import VisionAdapter
from agnosia.utils.compat import clip_feats


class Llava15Adapter(VisionAdapter):
    name = "llava15"
    tower_prefix = "vision_tower."
    n_blocks = 24
    read_block = 22
    cls_index = 0

    def __init__(self, model_id: str = "llava-hf/llava-1.5-7b-hf"):
        self.model_id = model_id

    def load(self, device, dtype=torch.float32):
        from transformers import AutoProcessor, LlavaForConditionalGeneration

        llava = LlavaForConditionalGeneration.from_pretrained(self.model_id, torch_dtype=dtype, low_cpu_mem_usage=True,
                                                      attn_implementation="eager")  # torch.func forward AD needs eager attention
        if llava.config.vision_feature_layer != -2 or llava.config.vision_feature_select_strategy != "default":
            raise ValueError("unexpected LLaVA feature layer / select strategy")
        self.tower = llava.vision_tower.to(device).eval()
        del llava
        self.processor = AutoProcessor.from_pretrained(self.model_id).image_processor
        self.device = device

    def views(self, images):
        px = self.processor(images=images, return_tensors="pt").pixel_values
        return px, torch.arange(len(images))

    def context(self, batch_size):
        return None

    def embed(self, pixels):
        vm = self.tower.vision_model
        return vm.pre_layrnorm(vm.embeddings(pixels.to(self.device, next(self.tower.parameters()).dtype)))

    def blocks(self):
        return self.tower.vision_model.encoder.layers

    def run_blocks(self, h, start, end, ctx):
        layers = self.blocks()
        for i in range(start, end + 1):
            h = layers[i](h, None, None)[0]
        return h

    def readout(self, h, ctx):
        return h[:, 1:]

    def mlp_param_names(self, i):
        p = f"vision_model.encoder.layers.{i}.mlp"
        return [f"{p}.fc1.weight", f"{p}.fc1.bias", f"{p}.fc2.weight", f"{p}.fc2.bias"]

    def mlp_out(self, i):
        return self.blocks()[i].mlp.fc2

    def clip_space(self, clip_model_hf: str = "openai/clip-vit-large-patch14-336"):
        """(image_fn, text_fn) in CLIP's shared space (step 1, readout=native):
        image_fn(output of block 23) = normalize(proj(post_layernorm(CLS))); text_fn(texts) =
        normalized CLIP text features."""
        import torch.nn.functional as F
        from transformers import CLIPModel, CLIPTokenizer

        clip = CLIPModel.from_pretrained(clip_model_hf, torch_dtype=torch.float32).to(self.device).eval()
        tok = CLIPTokenizer.from_pretrained(clip_model_hf)
        proj = clip.visual_projection.weight.detach()
        post_ln = self.tower.vision_model.post_layernorm
        self._clip = clip

        def image_fn(h):
            return F.normalize(post_ln(h[:, 0]) @ proj.T, dim=-1)

        @torch.no_grad()
        def text_fn(texts):
            t = tok(list(texts), return_tensors="pt", padding=True, truncation=True, max_length=77).to(self.device)
            return F.normalize(clip_feats(clip.get_text_features(**t)), dim=-1)

        return image_fn, text_fn
