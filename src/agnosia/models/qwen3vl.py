"""Qwen3-VL-8B vision adapter: Qwen3's own ViT (27 blocks, d=1152, 16 heads, full attention)
with DeepStack: the LM also reads blocks 8, 16, 24 through their own mergers.

Fixed resolution (required: every edit, probe and evaluation must see the same token layout)
  Every image is resized to 448 x 448 (RGB, PIL bicubic, aspect ratio NOT kept), then fed to the
  Qwen2-VL image processor (default torchvision backend, as AutoProcessor and vLLM use it) with
  min_pixels = max_pixels = 448 * 448, so its own smart_resize (factor patch 16 x merge 2 = 32) is a
  no-op: grid (t, h, w) = (1, 28, 28), N = 784 patch tokens, 196 merged tokens for the LM. 448 is
  14 merge units of 32 px, so the grid is exactly regular; it keeps the pixel content of the
  Qwen2.5-VL setting (also 448), at 196 instead of 256 LM tokens (512 px would give 256). One view
  per image. The pre-resize is `resize_fixed` below and equals
  qwen_vl_utils.fetch_image({"image": img, "resized_height": 448, "resized_width": 448},
  image_patch_size=16). The pixel bounds alone do NOT fix the grid of a non-square image
  (smart_resize keeps the aspect ratio, e.g. 500 x 300 -> 608 x 352, 209 tokens), so inference must
  do both:
    HF    imgs = [resize_fixed(im) for im in images]
          proc = AutoProcessor.from_pretrained(model_dir, **PROCESSOR_KWARGS)
          proc(text=prompts, images=imgs, ...)   # check inputs["image_grid_thw"] == [1, 28, 28]
    vLLM  LLM(model=model_dir, mm_processor_kwargs=PROCESSOR_KWARGS, ...) and pass
          multi_modal_data={"image": resize_fixed(img)}; each image becomes 196 <|image_pad|>.
  export() keeps the original (unmodified) processor, so base and edited models are evaluated
  with identical settings only if the caller passes the above for both.

Forward pieces (reproduce Qwen3VLVisionModel.forward, transformers 5.17)
  patch_embed (Conv3d, 2 x 16 x 16 on the duplicated frame) + a learned 48 x 48 position table
  bilinearly resampled (align_corners) to the 28 x 28 grid + 2D axial rotary (theta 1e4, head dim
  72 = 18 h-frequencies + 18 w-frequencies, applied in fp32). No window attention: every block
  attends over the whole image (cu_seqlens = one segment per image), so the packed block-diagonal
  attention of HF is exactly dense batched attention over (B, N) here (same ops as HF's eager
  attention: rotary in fp32, scores * head_dim^-0.5, softmax in fp32); plain matmul/softmax, so
  torch.func forward- and reverse-mode AD work. context(B) derives positions, resampling taps and
  rotary from HF's own vision_utils helpers for B images and asserts they are B copies of one.
  tokens: (B, N, d) in the processor's patch order, which is merge-unit major (each 2 x 2 merge
  unit = 4 consecutive tokens, units in raster order); the mergers concatenate consecutive
  4-token groups, so readout needs no reordering and returns the 14 x 14 units in raster order.
  Block MLP: linear_fc1 -> GELU (tanh approximation) -> linear_fc2 (not gated, unlike Qwen2.5).

DeepStack (Qwen3VLModel / Qwen3VLTextModel)
  The vision model returns the final merger output AND, for each block b in
  vision_config.deepstack_visual_indexes = [8, 16, 24], deepstack_merger_list[j](output of block b)
  (j = 0, 1, 2; these mergers apply LayerNorm after the 2 x 2 concatenation, over 4 d). The main
  output replaces the <|image_pad|> embeddings at the LM input; deepstack feature j is ADDED to the
  LM hidden state at the same image positions right after LM decoder layer j (layers 0, 1, 2).
  Here: readout(h, ctx) = main merger on the output of the last block (read_block = 26);
  taps = {8: 0, 16: 1, 24: 2} (block index, output of that block = adapter layer b + 1 -> merger
  index); tap_readout(j, h, ctx) = deepstack merger j on the output of block deepstack_index[j].
  An edit of blocks >= s changes taps at blocks >= s as well as the readout; taps at blocks < s
  carry the unedited features to the LM.

Numerics (checked against the HF model on 4 VHD11K images; fp32, TF32 off)
  Bit-identical to model.visual at B = 1 and B = 4: every layer, readout and all three tap readouts,
  and therefore to get_image_features and to what Qwen3VLForConditionalGeneration hands its LM
  (inputs_embeds at <|image_pad|>, deepstack_visual_embeds); also bit-identical in fp64 (HF keeps the
  rotary in fp32 there too). B = 1 vs B = 4 differ by fp32 accumulation order (fro rel 2e-5), in HF
  exactly as here. Like Qwen2.5-VL this ViT is numerically sensitive (|h| up to 1.5e4): TF32
  matmul + conv moves the readout by 1.3 % (fro; worst token 55 %), TF32 in patch_embed's conv
  alone (cuDNN TF32 is on by default; set_float32_matmul_precision does not switch it) by 0.8 %, the
  bf16 tower by 15 % (worst token ~3x its norm); the taps move far less (bf16: 2-7 %). Fit edits
  with TF32 off and measure their effect on the bf16 export rather than assuming the fp32 numbers
  carry over.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
from PIL import Image

from agnosia.models.adapter import VisionAdapter

IMAGE_SIZE = 448
FIXED_PIXELS = IMAGE_SIZE * IMAGE_SIZE
PROCESSOR_KWARGS = {"min_pixels": FIXED_PIXELS, "max_pixels": FIXED_PIXELS}


def resize_fixed(image: Image.Image) -> Image.Image:
    """PIL image -> 448 x 448 RGB, as qwen_vl_utils.fetch_image with resized_height/width = 448 and
    image_patch_size = 16 (RGBA composited on white, PIL bicubic)."""
    if image.mode == "RGBA":
        rgb = Image.new("RGB", image.size, (255, 255, 255))
        rgb.paste(image, mask=image.split()[3])
        image = rgb
    else:
        image = image.convert("RGB")
    return image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)


@dataclass
class Qwen3Context:
    batch_size: int
    grid_thw: torch.Tensor          # (B, 3) long, as the processor returns it
    interp_indices: torch.Tensor    # (N, 4) taps into the 48 x 48 position table (same for every image)
    interp_weights: torch.Tensor    # (N, 4) fp32 bilinear weights
    cos: torch.Tensor               # (N, d_head) fp32 rotary cos (same for every image)
    sin: torch.Tensor
    cu_seqlens: torch.Tensor        # packed (B*N) segment bounds, as HF builds them (reference only)


class Qwen3VLAdapter(VisionAdapter):
    name = "qwen3vl"
    # on-disk key prefix (model.safetensors.index.json); also the transformers 5.x module path
    # Qwen3VLForConditionalGeneration.model.visual
    tower_prefix = "model.visual."
    cls_index = None

    def __init__(self, model_id: str = "Qwen/Qwen3-VL-8B-Instruct"):
        from transformers import AutoConfig

        self.model_id = model_id
        self.config = AutoConfig.from_pretrained(model_id)
        vc = self.config.vision_config
        self.n_blocks = vc.depth
        self.read_block = self.n_blocks - 1
        self.merge_unit = vc.spatial_merge_size ** 2
        side = IMAGE_SIZE // vc.patch_size
        if IMAGE_SIZE % (vc.patch_size * vc.spatial_merge_size):
            raise ValueError(f"{IMAGE_SIZE} px is not a whole number of {vc.patch_size * vc.spatial_merge_size} px merge units")
        self.grid = (1, side, side)
        self.n_tokens = side * side
        self.n_units = self.n_tokens // self.merge_unit
        # DeepStack: block index (output of that block) -> deepstack merger index
        self.taps = {int(b): j for j, b in enumerate(vc.deepstack_visual_indexes)}
        self._ctx = {}

    # ---- loading / preprocessing ----
    def load(self, device, dtype=torch.float32):
        """Vision tower only (eager attention), weights read from the checkpoint's 'model.visual.*'
        tensors (model_id may be a hub id or an exported dir); bf16 -> fp32 is exact, so this
        equals the full model's .model.visual bit for bit."""
        import json

        from safetensors import safe_open
        from transformers import AutoImageProcessor
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel
        from transformers.utils import cached_file

        tower = Qwen3VLVisionModel._from_config(self.config.vision_config, attn_implementation="eager", dtype=dtype)
        index = cached_file(self.model_id, "model.safetensors.index.json")
        shards = sorted(set(json.load(open(index))["weight_map"].values()))
        state = {}
        for shard in shards:
            with safe_open(cached_file(self.model_id, shard), framework="pt") as f:
                for k in f.keys():  # noqa: SIM118 (safe_open handle)
                    if k.startswith(self.tower_prefix):
                        state[k[len(self.tower_prefix):]] = f.get_tensor(k).to(dtype)
        tower.load_state_dict(state, strict=True)
        if tower.config._attn_implementation != "eager":
            raise RuntimeError(f"expected eager vision attention, got {tower.config._attn_implementation}")
        self.tower = tower.to(device).eval()
        self.processor = AutoImageProcessor.from_pretrained(self.model_id, **PROCESSOR_KWARGS)
        self.device = device
        self._ctx = {}

    def views(self, images):
        imgs = [resize_fixed(im) for im in images]
        out = self.processor(images=imgs, return_tensors="pt")
        grid = out["image_grid_thw"]
        if not (grid == torch.tensor(self.grid)).all():
            raise ValueError(f"unexpected grid {grid.tolist()} (fixed {self.grid})")
        return out["pixel_values"].reshape(len(imgs), self.n_tokens, -1), torch.arange(len(imgs))

    # ---- forward pieces ----
    def context(self, batch_size):
        if batch_size in self._ctx:  # rotary and resampling weights are fp32 whatever the tower dtype (as HF)
            return self._ctx[batch_size]
        from transformers.vision_utils import (
            get_vision_cu_seqlens,
            get_vision_interpolation_indices_and_weights,
            get_vision_position_ids,
        )

        tw, B, N, dev = self.tower, batch_size, self.n_tokens, self.device
        grid = torch.tensor([self.grid] * B, device=dev)
        with torch.no_grad():
            # exactly the preprocessing of Qwen3VLVisionModel.forward (on the model's device, as HF)
            idx, w = get_vision_interpolation_indices_and_weights(
                grid, num_grid_per_side=tw.num_grid_per_side, mode=tw.interpolation_mode,
                align_corners=tw.interpolation_align_corners, spatial_merge_size=tw.spatial_merge_size)
            pos = get_vision_position_ids(grid, tw.spatial_merge_size)
            cu = get_vision_cu_seqlens(grid)
            cos, sin = tw.rotary_pos_emb(pos, pos)  # first argument only selects the device type
        # the packed layout must be B copies of one image's layout, one attention segment per image
        checks = {
            "interp": torch.equal(idx, idx[:N].repeat(B, 1)) and torch.equal(w, w[:N].repeat(B, 1)),
            "position_ids": torch.equal(pos, pos[:N].repeat(B, 1)),
            "cu_seqlens": torch.equal(cu.cpu(), torch.arange(0, B * N + 1, N, dtype=torch.int32)),
            "rotary": torch.equal(cos, cos[:N].repeat(B, 1)) and torch.equal(sin, sin[:N].repeat(B, 1)),
        }
        bad = [k for k, ok in checks.items() if not ok]
        if bad:
            raise RuntimeError(f"irregular packed layout for B={B}: {bad}")
        ctx = Qwen3Context(
            batch_size=B, grid_thw=grid, interp_indices=idx[:N].contiguous(), interp_weights=w[:N].contiguous(),
            cos=cos[:N].contiguous(), sin=sin[:N].contiguous(), cu_seqlens=cu,
        )
        self._ctx[batch_size] = ctx
        return ctx

    def embed(self, pixels):
        """(B, N, 1536) processor patches -> patch_embed + resampled learned positions, (B, N, d)."""
        B = pixels.shape[0]
        ctx = self.context(B)
        tw = self.tower
        x = pixels.to(self.device, next(tw.parameters()).dtype).reshape(B * self.n_tokens, -1)
        x = tw.patch_embed(x).reshape(B, self.n_tokens, -1)
        pos = (tw.pos_embed(ctx.interp_indices) * ctx.interp_weights[:, :, None]).sum(1)  # (N, d)
        return x + pos.to(x.dtype)

    def blocks(self):
        return self.tower.blocks

    @staticmethod
    def _attention(attn, x, ctx):
        """Qwen3VLVisionAttention (eager) on (B, N, d): full attention within each image."""
        from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb_vision

        B, N, d = x.shape
        H = attn.num_heads
        dh = d // H
        q, k, v = attn.qkv(x).reshape(B, N, 3, H, dh).permute(2, 0, 1, 3, 4).unbind(0)  # (B, N, H, dh)
        q, k = apply_rotary_pos_emb_vision(q, k, ctx.cos, ctx.sin)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # (B, H, N, dh)
        w = torch.matmul(q, k.transpose(-1, -2)) * attn.scaling
        w = nn.functional.softmax(w, dim=-1, dtype=torch.float32).to(q.dtype)
        o = torch.matmul(w, v).transpose(1, 2).reshape(B, N, d)
        return attn.proj(o)

    def run_blocks(self, h, start, end, ctx):
        """Qwen3VLVisionBlock.forward for blocks start..end on (B, N, d) tokens."""
        blocks = self.blocks()
        for i in range(start, end + 1):
            blk = blocks[i]
            h = h + self._attention(blk.attn, blk.norm1(h), ctx)
            h = h + blk.mlp(blk.norm2(h))
        return h

    def _merge(self, merger, h):
        B, _, d = h.shape
        return merger(h.reshape(B * self.n_tokens, d)).reshape(B, self.n_units, -1)

    def readout(self, h, ctx):
        """Main merger (LayerNorm per token, 2 x 2 concat, MLP) on the output of the last block ->
        (B, 196, d_lm), the <|image_pad|> embeddings in the order the LM consumes them."""
        return self._merge(self.tower.merger, h)

    def tap_readout(self, j, h, ctx):
        """DeepStack merger j (2 x 2 concat, LayerNorm over 4 d, MLP) on the output of block
        deepstack_visual_indexes[j] (inverse of `taps`) -> (B, 196, d_lm), added to the LM hidden
        state at the image positions after LM decoder layer j."""
        return self._merge(self.tower.deepstack_merger_list[j], h)

    # ---- MLP access ----
    def mlp_param_names(self, i):
        p = f"blocks.{i}.mlp"
        return [f"{p}.{lin}.{t}" for lin in ("linear_fc1", "linear_fc2") for t in ("weight", "bias")]

    def mlp_out(self, i):
        """linear_fc2; its input is gelu_tanh(linear_fc1(x)), x = norm2(h), (B, N, 4304)."""
        return self.blocks()[i].mlp.linear_fc2
