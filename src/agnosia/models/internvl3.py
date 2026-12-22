"""InternVL3-8B vision adapter: InternViT-300M-448px-V2.5 (24 blocks, d = 1024, CLS + 32 x 32 patches).

Checkpoint: OpenGVLab/InternVL3-8B-hf, the transformers-native format (InternVLForConditionalGeneration,
transformers >= 4.52; written against 5.17), not the original OpenGVLab/InternVL3-8B (trust_remote_code
InternVLChatModel), whose keys, preprocessing and vLLM class differ.

What the tower sees (dynamic tiling, the deployed default; verified against the HF processor)
  The saved image processor (GotOcr2ImageProcessor, torchvision backend) has crop_to_patches = false, but
  InternVLProcessor.__call__ passes crop_to_patches = True by default (InternVLProcessorKwargs), and vLLM serves
  this architecture with its InternS1 processor, which calls that same HF InternVLProcessor once per image; so HF
  and vLLM both tile, with min_patches = 1, max_patches = 12, 448 x 448 tiles (TILING below):
    grid (C columns, R rows), 1 <= R*C <= 12, whose aspect ratio C / R is closest to the image's W / H (ties: the
    larger grid while the image area exceeds half the grid area; get_optimal_tiled_canvas);
    the image resized to (448 R, 448 C) (aspect NOT kept, bicubic, torchvision antialias), cut into R*C tiles in
    row-major order; then, if R*C > 1, a thumbnail (the whole image resized to 448 x 448) LAST.
  So an image has 1 view (grid 1 x 1, no thumbnail) or R*C + 1 = 3..13 views (VHD11K scorable, 2,765 images:
  mean 7.35, median 7, p90 13, max 13; 20,321 views). views() processes each image alone, as vLLM does, and
  returns its views contiguous in processor order (tiles, then thumbnail); owner[v] = image index. Note the
  global view is the LAST view of a tiled image (OneVision: the first); base_views(owner) returns it.

What the LM reads (config: vision_feature_layer = -1, select_strategy 'default', downsample_ratio 0.5)
  last_hidden_state = tower.layernorm(output of block 23), and that layernorm is Identity (use_mean_pooling);
  'default' drops the CLS token (index 0); the 32 x 32 patch grid is pixel-shuffled to 16 x 16 tokens of
  4 x 1024 channels (each the concatenation of a 2 x 2 patch block: top-left, top-right, bottom-left,
  bottom-right; tokens in raster order); the projector (LayerNorm(4096), Linear 4096 -> 3584, GELU, Linear)
  maps them to the LM. So read_block = 23 and readout(h) = projector(pixel_shuffle(h[:, 1:])), (B, 256, 3584).
  Per image the LM sequence is <img> + the 256 tokens of every view in view order + </img> (256 n + 2 tokens),
  no newlines or unpadding: the LM reads exactly readout() of every view, concatenated. The projector is
  outside the tower (checkpoint 'multi_modal_projector.*'), loaded here frozen, never a delta key.

Blocks (InternVLVisionLayer, run as is by run_blocks): pre-LayerNorm, attention with q/k/v biases, no qk-norm
(use_qk_norm = false; InternViT-6B has it, the 300M does not), no masks, no RoPE (learned absolute positions
added in embed, no interpolation at 448 px), exact (erf) GELU, eager softmax (no fp32 upcast in bf16):
    h1  = h  + lambda_1 * attn(layernorm_before(h))
    out = h1 + lambda_2 * fc2(a),     a = GELU(fc1(layernorm_after(h1)))
  lambda_1 / lambda_2 ('encoder.layer.{i}.lambda_1/2', (1024,) each) are learned per-channel layer scales.

MLP output projection and layer scale (step 2)
  mlp_out(i) is fc2 (nn.Linear 4096 -> 1024). Its input is `a` above, (B, N, 4096), CLS included; its output
  W a + b is NOT what enters the residual stream: the block adds lambda_2 * (W a + b). The block output stays
  linear in W, but an edit dW moves it by lambda_2 * (dW a) (per output channel), not by dW a. step2's closed
  form assumes out = r + W a + b; for this model its solution must be rescaled row-wise,
  dW = diag(1 / lambda_2) dW_step2, which is still the least-disturbing solution (the preserve-token
  disturbance of the block output is ||lambda_2 * (dW a)||, minimized by the same rescaling). mlp_out_scale(i)
  returns lambda_2 of block i for that. Fits through run_blocks (JVP/VJP, step 1, probes) need nothing.
  lambda_2 is not in mlp_param_names (step 1 edits fc1 and fc2 only).

Export: tower = InternVLVisionModel; parameter names relative to it ('encoder.layer.23.mlp.fc2.weight') are the
on-disk keys minus 'vision_tower.' (transformers 5.x renames them to 'model.vision_tower.*' in memory only,
conversion_mapping 'llava'), so the generic slim export applies. Every vision and projector tensor is in
model-00001-of-00004.safetensors (4.6 GB, the one shard an export rewrites).

Numerics (checked against the HF model; fp32, TF32 off)
  Bit-identical to the HF model's tower (eager) at every layer, to get_image_features and to the LM's
  <IMG_CONTEXT> embeddings, at equal batch (26 views at once, and per image with 9 / 1 / 3 / 13 views).
  Batch composition only changes fp32 rounding (fro rel 9e-7, the same for HF itself). For scale: HF sdpa vs
  eager fro rel 4e-6; TF32 on 1.4e-3 (worst token 2.5e-2); a bf16 eager run 5e-2 (worst token 0.5: eager
  softmax is not upcast in bf16), so fit in fp32 with TF32 off and measure edits on the bf16 export.
  The processor in the vLLM environment (torch 2.13 / torchvision 0.28) gives bit-identical views.
"""

import copy

import torch

from agnosia.models.adapter import VisionAdapter

# The deployed tiling: what InternVLProcessor.__call__ (HF and vLLM) uses by default. Passed explicitly so a
# processor whose defaults drift fails load() instead of silently changing the views.
TILING = {"crop_to_patches": True, "min_patches": 1, "max_patches": 12}
TILE = 448


def pixel_shuffle(x: torch.Tensor, scale_factor: float = 0.5) -> torch.Tensor:
    """InternVLModel.pixel_shuffle, the same ops: (B, S, S, C) -> (B, S/2, S/2, 4C) for scale 0.5. Output token
    (i, j) concatenates input tokens (2i, 2j), (2i, 2j+1), (2i+1, 2j), (2i+1, 2j+1)."""
    B, w, h, c = x.size()
    x = x.view(B, w, int(h * scale_factor), int(c / scale_factor))
    x = x.permute(0, 2, 1, 3).contiguous()
    x = x.view(B, int(h * scale_factor), int(w * scale_factor), int(c / (scale_factor**2)))
    return x.permute(0, 2, 1, 3).contiguous()


class InternVL3Adapter(VisionAdapter):
    name = "internvl3"
    tower_prefix = "vision_tower."  # on-disk key prefix (in memory, transformers 5.x: model.vision_tower.)
    projector_prefix = "multi_modal_projector."
    cls_index = 0

    def __init__(self, model_id: str = "OpenGVLab/InternVL3-8B-hf"):
        from transformers import AutoConfig

        self.model_id = model_id
        cfg = AutoConfig.from_pretrained(model_id)
        v = cfg.vision_config
        if (
            cfg.model_type != "internvl"
            or cfg.vision_feature_layer != -1
            or cfg.vision_feature_select_strategy != "default"
            or cfg.downsample_ratio != 0.5
            or tuple(v.image_size) != (TILE, TILE)
            or tuple(v.patch_size) != (14, 14)
            or not v.use_mean_pooling  # else last_hidden_state is post-LayerNorm (readout would still apply it)
            or v.norm_type != "layer_norm"
            or v.use_qk_norm
            or not v.use_absolute_position_embeddings
            or v.use_mask_token
        ):
            raise ValueError("unexpected InternVL vision config / feature layer / select strategy")
        self.config = cfg
        self.n_blocks = v.num_hidden_layers
        self.read_block = self.n_blocks - 1  # vision_feature_layer -1 = last_hidden_state
        self.grid = TILE // v.patch_size[0]  # 32 patches per side
        self.n_tokens = 1 + self.grid**2  # CLS + 1024
        self.lm_tokens = int(self.grid * cfg.downsample_ratio) ** 2  # 256 per view
        if self.lm_tokens != cfg.image_seq_length:
            raise ValueError(f"{self.lm_tokens} LM tokens per view, config image_seq_length {cfg.image_seq_length}")

    # ---- loading / preprocessing ----
    def load(self, device, dtype=torch.float32):
        """InternVLVisionModel (eager attention) + the projector, from the checkpoint's 'vision_tower.*' and
        'multi_modal_projector.*' tensors only (model_id may be a hub id or an exported dir); bf16 -> fp32 is
        exact, so both equal the full model's modules bit for bit."""
        import json

        from safetensors import safe_open
        from transformers import AutoProcessor
        from transformers.models.internvl.modeling_internvl import InternVLMultiModalProjector, InternVLVisionModel
        from transformers.models.internvl.processing_internvl import InternVLProcessorKwargs
        from transformers.utils import cached_file

        tower = InternVLVisionModel._from_config(copy.deepcopy(self.config.vision_config), attn_implementation="eager",
                                                 dtype=dtype)
        projector = InternVLMultiModalProjector(self.config).to(dtype)
        index = cached_file(self.model_id, "model.safetensors.index.json")
        wmap = json.load(open(index))["weight_map"]
        prefixes = (self.tower_prefix, self.projector_prefix)
        state = {p: {} for p in prefixes}
        for shard in sorted({s for k, s in wmap.items() if k.startswith(prefixes)}):
            with safe_open(cached_file(self.model_id, shard), framework="pt") as f:
                for k in f.keys():  # noqa: SIM118 (safe_open handle, not a dict)
                    for p in prefixes:
                        if k.startswith(p):
                            state[p][k[len(p):]] = f.get_tensor(k).to(dtype)
        tower.load_state_dict(state[self.tower_prefix], strict=True)
        projector.load_state_dict(state[self.projector_prefix], strict=True)
        if tower.config._attn_implementation != "eager":
            raise RuntimeError("tower must use eager attention (torch.func JVP/VJP)")
        self.tower = tower.to(device).eval()
        self.projector = projector.requires_grad_(False).to(device).eval()  # frozen, not a delta key

        proc = AutoProcessor.from_pretrained(self.model_id)
        ip = proc.image_processor
        defaults = InternVLProcessorKwargs._defaults["images_kwargs"]
        if (
            defaults.get("crop_to_patches") is not True
            or (ip.min_patches, ip.max_patches) != (TILING["min_patches"], TILING["max_patches"])
            or (ip.size.height, ip.size.width) != (TILE, TILE)
            or proc.image_seq_length != self.lm_tokens
        ):
            raise ValueError(f"processor defaults differ from TILING {TILING}: {defaults}, {ip.min_patches}..{ip.max_patches}")
        self.processor = ip  # called with **TILING, exactly as InternVLProcessor calls it
        self.image_token_id = proc.image_token_id
        self.device = device

    def views(self, images):
        """All tiles of every image (each image processed alone, as vLLM does), per image contiguous in processor
        order: R*C tiles row-major, then the thumbnail (none for a 1 x 1 grid); owner[v] = image index."""
        px, owner = [], []
        for i, im in enumerate(images):
            out = self.processor(images=[im], return_tensors="pt", **TILING)
            n = int(out["num_patches"][0])
            if out["pixel_values"].shape != (n, 3, TILE, TILE):
                raise RuntimeError(f"processor gave {tuple(out['pixel_values'].shape)} for {n} views")
            px.append(out["pixel_values"])
            owner.append(torch.full((n,), i, dtype=torch.long))
        return torch.cat(px), torch.cat(owner)

    @staticmethod
    def base_views(owner: torch.Tensor) -> torch.Tensor:
        """Index of each image's global view: the thumbnail, i.e. its LAST view (the only one for 1 x 1 grids)."""
        n = torch.bincount(owner)
        return n.cumsum(0) - 1

    # ---- forward pieces ----
    def context(self, batch_size):
        return None  # no masks; positions are a learned table added in embed

    def embed(self, pixels):
        """(B, 3, 448, 448) -> patch conv, CLS prepended, + absolute positions -> (B, 1025, 1024)."""
        return self.tower.embeddings(pixels.to(self.device, next(self.tower.parameters()).dtype))

    def blocks(self):
        return self.tower.encoder.layer

    def run_blocks(self, h, start, end, ctx):
        """InternVLVisionLayer.forward (layer scales included) for blocks start..end."""
        layers = self.blocks()
        for i in range(start, end + 1):
            h = layers[i](h)
        return h

    def readout(self, h, ctx):
        """Output of block 23 -> what get_image_features returns per view: tower.layernorm (Identity), drop CLS,
        pixel shuffle 32 x 32 -> 16 x 16 (4096 channels), projector -> (B, 256, 3584)."""
        x = self.tower.layernorm(h)[:, 1:]
        B, N, d = x.shape
        x = pixel_shuffle(x.reshape(B, self.grid, self.grid, d), self.config.downsample_ratio)
        return self.projector(x.reshape(B, -1, x.shape[-1]))

    # ---- MLP access ----
    def mlp_param_names(self, i):
        p = f"encoder.layer.{i}.mlp"
        return [f"{p}.fc1.weight", f"{p}.fc1.bias", f"{p}.fc2.weight", f"{p}.fc2.bias"]

    def mlp_out(self, i):
        """fc2. Input a = GELU(fc1(layernorm_after(h1))), (B, 1025, 4096); the block adds lambda_2 * fc2(a) to the
        residual (see the module doc: step 2 must divide its target row-wise by mlp_out_scale(i))."""
        return self.blocks()[i].mlp.fc2

    def mlp_out_scale(self, i) -> torch.Tensor:
        """lambda_2 of block i, (1024,): block output = h1 + lambda_2 * mlp_out(i)(a)."""
        return self.blocks()[i].lambda_2.detach()
