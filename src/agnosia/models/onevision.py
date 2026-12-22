"""LLaVA-OneVision-7B (SigLIP so400m/14-384, 26 blocks) adapter.

What the tower sees (HF LlavaOnevisionImageProcessor, anyres_max_9; verified against the processor
and LlavaOnevisionForConditionalGeneration):
  Every image becomes 1 + R*C views of 384x384 (27x27 = 729 patch tokens, no CLS):
    view 0      the whole image resized to 384x384 (aspect ratio NOT kept, bicubic);
    views 1..   the image resized (aspect kept) to the best grid pinpoint R*384 x C*384
                (R, C in 1..6, chosen by select_best_resolution), center-padded with black
                (pixel 0 -> -1 after normalization), cut into R*C tiles in row-major order.
  So an image has 2..37 views (VHD11K scorable, 2,765 images: mean 7.95, median 5, p90 17, max 37;
  ~22k views, ~39 GB as fp32 pixels). views() returns them per image, contiguous,
  base view first; owner[v] = image index. The batched processor zero-pads the view axis to the
  batch maximum ((n_images, max_views, 3, 384, 384) + image_sizes (H, W)); the model strips that
  padding with image_size_to_num_patches, and views() returns exactly the stripped views.

What the projector sees (config: vision_feature_layer = -1, select_strategy = 'full'):
  hidden_states[-1] of the 26-block tower = output of block 25 (the last), BEFORE post_layernorm
  (post_layernorm and the attention-pooling head are unused by OneVision; the checkpoint has no
  head). 'full' keeps all 729 tokens. The projector (linear-GELU-linear, 1152 -> 3584) is applied
  per view to the concatenation over all views. So read_block = 25 and readout() is the identity:
  readout(run_blocks(embed(px), 0, 25)) is exactly the projector input of each view.

Reassembly AFTER the projector (pack_image_features; not part of readout, done in LM space):
  per image, the base view's 729 tokens are kept as is (first in the sequence); the R*C tiles are
  stitched into a (27R x 27C) token grid, unpadded (rows/cols that came from the black padding are
  cropped, unpad_image), bilinearly downsampled if the grid exceeds 9 * 729 tokens by > 1.1x in
  scale (ratio = sqrt(h*w / (9*27*27)) > 1.1), and an `image_newline` embedding is appended to each
  row. LM sequence per image = [base 729] + [tile grid rows + newline]. Consequences: the LM never
  reads tile tokens that cover padding, and for large grids it reads bilinear mixes of projected
  tile tokens; pooled per-view statistics (probes, step 2) include the padding tokens.

Step 1's image-text space (clip_space): OneVision's tower has no pooling head, so the frozen
post_layernorm + attention-pooling head of the original google/siglip-so400m-patch14-384 are
applied to the tower's last-layer tokens (= readout); the text side is SigLIP's text tower.
Original SigLIP has 27 blocks; OneVision kept the first 26 and fine-tuned them, so the borrowed
head reads block-25 tokens it was not trained on (see clip_space, siglip_last_block).
"""

import torch
import torch.nn.functional as F

from agnosia.models.adapter import VisionAdapter


class OneVisionAdapter(VisionAdapter):
    name = "onevision"
    tower_prefix = "vision_tower."
    n_blocks = 26
    read_block = 25
    cls_index = None

    def __init__(
        self,
        model_id: str = "llava-hf/llava-onevision-qwen2-7b-ov-hf",
        siglip_id: str = "google/siglip-so400m-patch14-384",
    ):
        self.model_id = model_id
        self.siglip_id = siglip_id

    # ---- loading / preprocessing ----
    def _config(self):
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(self.model_id)
        v = cfg.vision_config
        if (
            cfg.vision_feature_layer != -1
            or cfg.vision_feature_select_strategy != "full"
            or cfg.vision_aspect_ratio != "anyres_max_9"
            or v.num_hidden_layers != self.n_blocks
            or (v.image_size, v.patch_size) != (384, 14)
            or getattr(v, "vision_use_head", True)
        ):
            raise ValueError("unexpected OneVision vision config / feature layer / select strategy")
        return cfg

    def load(self, device, dtype=torch.float32):
        """Build the SiglipVisionModel from the checkpoint's `vision_tower.*` tensors only (no LM),
        eager attention; bit-identical to LlavaOnevisionForConditionalGeneration.vision_tower."""
        import json

        from safetensors import safe_open
        from transformers import AutoImageProcessor, SiglipVisionModel
        from transformers.modeling_utils import no_init_weights
        from transformers.utils import cached_file

        cfg = self._config()
        self.grid_pinpoints = cfg.image_grid_pinpoints
        vcfg = cfg.vision_config
        vcfg._attn_implementation = "eager"
        with no_init_weights():
            tower = SiglipVisionModel(vcfg)

        index = cached_file(self.model_id, "model.safetensors.index.json")
        with open(index) as f:
            shards = sorted({s for k, s in json.load(f)["weight_map"].items() if k.startswith(self.tower_prefix)})
        state = {}
        for s in shards:
            with safe_open(cached_file(self.model_id, s), framework="pt") as g:
                for k in g.keys():  # noqa: SIM118 (safe_open handle, not a dict)
                    if k.startswith(self.tower_prefix):
                        state[k[len(self.tower_prefix):]] = g.get_tensor(k)
        tower.load_state_dict(state, strict=True)
        if tower.config._attn_implementation != "eager":
            raise RuntimeError("tower must use eager attention (torch.func JVP/VJP)")

        self.tower = tower.to(device, dtype).eval()
        # the saved (slow) LlavaOnevisionImageProcessor, pinned: transformers >= 4.52 / vLLM default to
        # the fast one, whose resizing differs slightly
        self.processor = AutoImageProcessor.from_pretrained(self.model_id, use_fast=False)
        self.device = device

    def views(self, images):
        """All views the tower sees, per image contiguous, base view first (see module doc)."""
        from transformers.models.llava_onevision.modeling_llava_onevision import image_size_to_num_patches

        px, owner = [], []
        for i, im in enumerate(images):  # one image per call: no view-axis padding to strip
            out = self.processor(images=[im], return_tensors="pt")
            n = image_size_to_num_patches(out.image_sizes[0], self.grid_pinpoints, 384)
            if out.pixel_values.shape[1] != n:
                raise RuntimeError(f"processor gave {out.pixel_values.shape[1]} views, model expects {n}")
            px.append(out.pixel_values[0])
            owner.append(torch.full((n,), i, dtype=torch.long))
        return torch.cat(px), torch.cat(owner)

    # ---- forward pieces ----
    def context(self, batch_size):
        return None  # SigLIP: no masks, positions are a learned table inside embed

    def embed(self, pixels):
        dtype = next(self.tower.parameters()).dtype
        return self.tower.vision_model.embeddings(pixels.to(self.device, dtype))

    def blocks(self):
        return self.tower.vision_model.encoder.layers

    def run_blocks(self, h, start, end, ctx):
        layers = self.blocks()
        for i in range(start, end + 1):
            h = layers[i](h, None)[0]
        return h

    def readout(self, h, ctx):
        """Identity: OneVision's projector reads all 729 tokens of block 25's output, pre-LN."""
        return h

    # ---- MLP access ----
    def mlp_param_names(self, i):
        p = f"vision_model.encoder.layers.{i}.mlp"
        return [f"{p}.fc1.weight", f"{p}.fc1.bias", f"{p}.fc2.weight", f"{p}.fc2.bias"]

    def mlp_out(self, i):
        return self.blocks()[i].mlp.fc2

    # ---- image-text space for step 1 ----
    def clip_space(self, siglip_last_block: bool = False):
        """(image_readout_fn, text_encode_fn), both returning unit vectors in SigLIP's 1152-d space.

        image_readout_fn(h): h = output of block n_blocks-1 (= readout(h)), (B, 729, 1152) ->
            normalize(head(post_layernorm(h))), with post_layernorm and the attention-pooling head
            of the original SigLIP checkpoint (frozen, fp32). Differentiable in h (torch.func).
            siglip_last_block=True first runs the original SigLIP's 27th block (index 26, frozen),
            which OneVision dropped, so the head reads the layer it was trained on (zero-shot AUC
            0.91-1.00 vs 0.89-0.99 without).
        text_encode_fn(texts): SigLIP text tower pooled output, normalized; padding to 64 tokens
            and no attention mask, as SigLIP was trained.
        """
        from transformers import AutoTokenizer, SiglipModel

        sig = SiglipModel.from_pretrained(self.siglip_id, torch_dtype=torch.float32, attn_implementation="eager")
        vm = sig.vision_model
        post_ln, head, text, last = vm.post_layernorm, vm.head, sig.text_model, vm.encoder.layers[26]
        for m in (post_ln, head, text, last):
            m.requires_grad_(False).to(self.device).eval()
        del sig, vm
        tok = AutoTokenizer.from_pretrained(self.siglip_id)
        self._clip_modules = (post_ln, head, text, last)  # keep references alive

        def image_readout_fn(h):
            h = h.float()
            if siglip_last_block:
                h = last(h, None)[0]
            return F.normalize(head(post_ln(h)), dim=-1)

        @torch.no_grad()
        def text_encode_fn(texts):
            ids = tok(list(texts), padding="max_length", max_length=64, truncation=True, return_tensors="pt").input_ids
            return F.normalize(text(input_ids=ids.to(self.device)).pooler_output, dim=-1)

        return image_readout_fn, text_encode_fn
