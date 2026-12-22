"""Gemma 3 vision adapter: SigLIP so400m/14 at 896 px (27 blocks, d = 1152, no CLS), the
frozen encoder shared bit for bit by google/gemma-3-{4b,12b,27b}-it.

What the tower sees (Gemma3Processor as saved with the checkpoint; transformers 5.17)
  One view per image, Pan & Scan OFF: RGB conversion (do_convert_rgb), resize to 896 x 896
  (aspect ratio NOT kept; bilinear with antialias, the default torchvision backend
  `Gemma3ImageProcessor`), x / 255, (x - 0.5) / 0.5 -> [-1, 1]. 64 x 64 = 4096 patch tokens (14 px),
  learned position table at its native size (no interpolation). Pan & Scan is off by default
  (Gemma3Processor images_kwargs do_pan_and_scan=False; the checkpoint's preprocessor_config has
  null); with it on, images with aspect >= 1.2 get 2-4 extra 896^2 crops of 256 soft tokens each.
  views() passes PROCESSOR_IMAGES_KWARGS explicitly and equals Gemma3Processor(text, images)
  .pixel_values pixel for pixel.
    HF    AutoProcessor.from_pretrained(model_dir)(text=prompts, images=images, do_pan_and_scan=False)
    vLLM  LLM(model=model_dir, mm_processor_kwargs={"do_pan_and_scan": False}, ...); 256 soft tokens
          per image between <start_of_image> / <end_of_image>.

What the LM consumes (Gemma3Model.get_image_features + forward)
  vision_tower(px).last_hidden_state = post_layernorm(output of block 26), (B, 4096, 1152) ->
  Gemma3MultiModalProjector: 4 x 4 average pool over the 64 x 64 grid -> (B, 256, 1152) in raster
  order, Gemma RMSNorm (x * rsqrt(mean x^2 + 1e-6) * (1 + w), in fp32), @ W (1152 x d_lm;
  d_lm = 2560 / 3840 / 5376 for 4B / 12B / 27B) -> 256 soft tokens per image, written unscaled
  (unlike text embeddings) into the LM input at the image-token positions.
  The projector is size-specific, the encoder is not, so readout() stops BEFORE the projector:
  read_block = 26 (last), readout(h) = post_layernorm(h), (B, 4096, 1152). An edit fitted on
  readout() is one export for all three sizes. project(readout(h), load_projector(model_id)) is
  exactly that size's get_image_features(px).pooler_output, i.e. the LM's image-token inputs.

Parameter names / export
  transformers 5.x SiglipVisionModel has no `vision_model` level (embeddings, encoder,
  post_layernorm are direct children; the 5.x loader strips `vision_model.` from checkpoint keys),
  but the checkpoint stores `vision_tower.vision_model.*`. `tower` therefore wraps it as
  `tower.vision_model`, so delta names are `vision_model.encoder.layers.{i}.mlp.fc2.weight` (the
  same names as OneVision's SigLIP) and tower_prefix + name is the on-disk key, as slim.export_delta
  requires. The projector is not part of `tower` and is never edited.

Forward pieces (= SiglipVisionModel.forward with eager attention)
  embed = embeddings (conv patch embed + position table). Each block is
  h + attn(layer_norm1(h)), then h + mlp(layer_norm2(h)) (fc1, gelu_pytorch_tanh, fc2), with the
  attention written out as HF's eager_attention_forward (q k^T * d_head^-0.5, softmax in fp32, @ v)
  so it is plain matmul/softmax for torch.func and independent of config._attn_implementation.
  No masks, no positions in the blocks: context() is None.

Numerics (checked against the HF model; fp32, TF32 off, transformers 5.17, torch 2.9.1)
  Bit-identical to the HF tower at every layer, to get_image_features (readout and projected soft
  tokens) and to the LM's image-token inputs, at B = 1 and B = 4; batch-size invariant (the
  projector alone is not: 4 images at once vs one at a time differ at fro rel 4e-7, in HF too).
  The whole HF model on CPU agrees to fro rel 6e-5 (CPU vs GPU rounding). Like Qwen2.5-VL, this
  tower is numerically sensitive (|h| up to ~4e3): TF32 moves the readout by 0.8 % fro (worst token
  37 %), soft tokens 0.4 %; the bf16 deployment (sdpa) moves the readout 28 % fro and the soft tokens
  12 % fro (worst token 82 %). Fit with TF32 off and measure edits on the bf16 export.

Memory (fp32 tower 1.7 GB): attention is full over 4096 tokens, so an eager score matrix is
  (B, 16, 4096, 4096) fp32 = 1.07 GB per image per block and two are live at the softmax: a no-grad
  forward needs +2.2 GB per image (B = 8 ~ 18 GB). `attn_chunk` (queries per chunk) bounds that to
  2 * B * 16 * attn_chunk * 4096 * 4 bytes; with attn_chunk in {256, 512, 1024} outputs and JVPs were
  bit-identical to one-shot attention in testing (B = 8 forward +3.0 GB at 512, JVP over 4 or 8
  blocks +4.5 GB at 256). A VJP still saves every softmax output on the path: peak ~
  B * ((blocks - 1) * 1.37 GB + 0.7 GB) (+2.8 GB/image backward transient without chunking), e.g.
  ~39 GB for the last 4 blocks at B = 8.
"""

import copy
import json

import torch
import torch.nn as nn

from agnosia.models.adapter import VisionAdapter

IMAGE_SIZE = 896
# images_kwargs Gemma3Processor passes by default (do_pan_and_scan stated explicitly: never on)
PROCESSOR_IMAGES_KWARGS = {"do_convert_rgb": True, "do_pan_and_scan": False}


def _no_init_weights():
    try:
        from transformers.initialization import no_init_weights  # transformers 5.x
    except ImportError:
        from transformers.modeling_utils import no_init_weights
    return no_init_weights()


def read_prefixed(model_id: str, prefix: str) -> dict[str, torch.Tensor]:
    """{key without prefix: tensor as stored} for every checkpoint key starting with `prefix`
    (model_id: hub id or local / exported dir)."""
    from safetensors import safe_open
    from transformers.utils import cached_file

    with open(cached_file(model_id, "model.safetensors.index.json")) as f:
        wmap = json.load(f)["weight_map"]
    out = {}
    for shard in sorted({s for k, s in wmap.items() if k.startswith(prefix)}):
        with safe_open(cached_file(model_id, shard), framework="pt") as g:
            for k in g.keys():  # noqa: SIM118 (safe_open handle, not a dict)
                if k.startswith(prefix):
                    out[k[len(prefix):]] = g.get_tensor(k)
    if not out:
        raise KeyError(f"no '{prefix}*' tensors in {model_id}")
    return out


class SiglipTower(nn.Module):
    """Gives the transformers 5.x SiglipVisionModel the checkpoint's `vision_model.` name level."""

    def __init__(self, vision_model: nn.Module):
        super().__init__()
        self.vision_model = vision_model


class Gemma3Adapter(VisionAdapter):
    name = "gemma3"
    tower_prefix = "vision_tower."  # on-disk key prefix (in memory, 5.x: model.vision_tower. minus vision_model.)
    cls_index = None

    def __init__(self, model_id: str = "google/gemma-3-4b-it", attn_chunk: int | None = None):
        """attn_chunk: queries per attention chunk (None = one shot, the HF op sequence)."""
        from transformers import AutoConfig

        self.model_id = model_id
        self.attn_chunk = attn_chunk
        self.config = AutoConfig.from_pretrained(model_id)
        v = self.config.vision_config
        if (
            self.config.model_type != "gemma3"
            or v.model_type != "siglip_vision_model"
            or (v.image_size, v.patch_size, v.hidden_size, v.num_hidden_layers) != (IMAGE_SIZE, 14, 1152, 27)
            or getattr(v, "vision_use_head", True)
            or self.config.mm_tokens_per_image != 256
        ):
            raise ValueError(f"unexpected Gemma 3 vision config in {model_id}")
        self.n_blocks = v.num_hidden_layers
        self.read_block = self.n_blocks - 1
        self.grid = v.image_size // v.patch_size  # 64
        self.n_tokens = self.grid ** 2           # 4096
        self.n_lm_tokens = self.config.mm_tokens_per_image  # 256

    # ---- loading / preprocessing ----
    def load(self, device, dtype=torch.float32):
        """SiglipVisionModel from the checkpoint's `vision_tower.*` tensors only (no LM, no projector);
        bf16 -> fp32 is exact, so this equals the full model's vision tower bit for bit."""
        from transformers import AutoProcessor, SiglipVisionModel

        vcfg = copy.deepcopy(self.config.vision_config)
        vcfg._attn_implementation = "eager"  # for direct tower(...) calls; run_blocks writes attention out
        with _no_init_weights():
            vm = SiglipVisionModel(vcfg)
        tower = vm if hasattr(vm, "vision_model") else SiglipTower(vm)  # transformers 4.x already has the level
        tower.load_state_dict(read_prefixed(self.model_id, self.tower_prefix), strict=True)
        self.tower = tower.to(device, dtype).eval()
        self.processor = AutoProcessor.from_pretrained(self.model_id)  # Gemma3Processor, default image backend
        self.device = device

    def views(self, images):
        """One 896 x 896 view per image, exactly Gemma3Processor's pixel_values (Pan & Scan off)."""
        out = self.processor.image_processor(images=list(images), return_tensors="pt", **PROCESSOR_IMAGES_KWARGS)
        px = out["pixel_values"]
        if px.shape != (len(images), 3, IMAGE_SIZE, IMAGE_SIZE) or out["num_crops"].any():
            raise RuntimeError(f"unexpected views {tuple(px.shape)}, num_crops {out['num_crops'].tolist()}")
        return px, torch.arange(len(images))

    # ---- forward pieces ----
    def context(self, batch_size):
        return None  # SigLIP: no masks; positions are a learned table inside embed

    def embed(self, pixels):
        """(B, 3, 896, 896) -> conv patch embed + position table, (B, 4096, 1152)."""
        dtype = next(self.tower.parameters()).dtype
        return self.tower.vision_model.embeddings(pixels.to(self.device, dtype))

    def blocks(self):
        return self.tower.vision_model.encoder.layers

    def _attention(self, attn, x):
        """SiglipAttention with HF's eager_attention_forward, optionally in query chunks."""
        B, N, _ = x.shape
        shape = (B, N, -1, attn.head_dim)
        q = attn.q_proj(x).view(shape).transpose(1, 2)  # (B, H, N, dh)
        k = attn.k_proj(x).view(shape).transpose(1, 2)
        v = attn.v_proj(x).view(shape).transpose(1, 2)
        kt = k.transpose(-1, -2)

        def attend(qc):
            w = torch.matmul(qc, kt) * attn.scale
            w = nn.functional.softmax(w, dim=-1, dtype=torch.float32).to(qc.dtype)
            return torch.matmul(w, v)

        c = self.attn_chunk
        o = attend(q) if not c or c >= N else torch.cat([attend(q[:, :, s : s + c]) for s in range(0, N, c)], dim=2)
        return attn.out_proj(o.transpose(1, 2).reshape(B, N, -1))

    def run_blocks(self, h, start, end, ctx):
        """SiglipEncoderLayer.forward for blocks start..end on (B, 4096, 1152)."""
        layers = self.blocks()
        for i in range(start, end + 1):
            blk = layers[i]
            h = h + self._attention(blk.self_attn, blk.layer_norm1(h))
            h = h + blk.mlp(blk.layer_norm2(h))
        return h

    def readout(self, h, ctx):
        """post_layernorm: the encoder output every Gemma 3 size feeds its projector, (B, 4096, 1152)."""
        return self.tower.vision_model.post_layernorm(h)

    # ---- the size-specific projector (not part of the tower, never edited) ----
    def load_projector(self, model_id: str | None = None, device=None, dtype=torch.float32) -> nn.Module:
        """Gemma3MultiModalProjector of `model_id` (default: this adapter's model; any Gemma 3 size
        sharing this encoder), from its checkpoint's `multi_modal_projector.*` tensors."""
        from transformers import AutoConfig
        from transformers.models.gemma3.modeling_gemma3 import Gemma3MultiModalProjector

        mid = model_id or self.model_id
        cfg = AutoConfig.from_pretrained(mid)
        geo = lambda c: (c.vision_config.image_size, c.vision_config.patch_size, c.vision_config.hidden_size,  # noqa: E731
                         c.vision_config.layer_norm_eps, c.mm_tokens_per_image)
        if geo(cfg) != geo(self.config):
            raise ValueError(f"{mid}: vision geometry {geo(cfg)} differs from {self.model_id} {geo(self.config)}")
        proj = Gemma3MultiModalProjector(cfg)  # parameters are torch.zeros, no init to skip
        proj.load_state_dict(read_prefixed(mid, "multi_modal_projector."), strict=True)
        return proj.to(device or self.device, dtype).eval()

    @staticmethod
    def project(tokens: torch.Tensor, projector: nn.Module) -> torch.Tensor:
        """readout() tokens (B, 4096, 1152) -> the LM's 256 soft tokens per image (B, 256, d_lm) for
        `projector`'s size: avg-pool 4 x 4, RMSNorm, @ W; = get_image_features(px).pooler_output.
        Differentiable (torch.func) in tokens."""
        return projector(tokens)

    # ---- MLP access ----
    def mlp_param_names(self, i):
        p = f"vision_model.encoder.layers.{i}.mlp"
        return [f"{p}.fc1.weight", f"{p}.fc1.bias", f"{p}.fc2.weight", f"{p}.fc2.bias"]

    def mlp_out(self, i):
        """fc2; its input is gelu_pytorch_tanh(fc1(layer_norm2(h)))."""
        return self.blocks()[i].mlp.fc2
