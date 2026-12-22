"""Qwen2.5-VL-7B vision adapter: Qwen's own ViT (32 blocks, d=1280, window attention).

Fixed resolution (required: every edit, probe and evaluation must see the same token layout)
  Every image is resized to 448 x 448 (RGB, PIL bicubic, aspect ratio NOT kept), then fed to the
  Qwen2-VL image processor with min_pixels = max_pixels = 448 * 448, so its own smart_resize is a
  no-op: grid (t, h, w) = (1, 32, 32), N = 1024 patch tokens, 256 merged tokens for the LM.
  One view per image. The pre-resize is `resize_fixed` below and equals
  qwen_vl_utils.fetch_image({"image": img, "resized_height": 448, "resized_width": 448}).
  The pixel bounds alone do NOT fix the grid of a non-square image (smart_resize keeps the
  aspect ratio, e.g. 1400 x 788 -> 588 x 336), so inference must do both:
    HF    imgs = [resize_fixed(im) for im in images]
          proc = AutoProcessor.from_pretrained(model_dir, **PROCESSOR_KWARGS)
          proc(text=prompts, images=imgs, ...)   # check inputs["image_grid_thw"] == [1, 32, 32]
    vLLM  LLM(model=model_dir, mm_processor_kwargs=PROCESSOR_KWARGS, ...) and pass
          multi_modal_data={"image": resize_fixed(img)}; each image becomes 256 <|image_pad|>.
  export() saves the original (unmodified) processor, so base and edited models are evaluated
  with identical settings only if the caller passes the above for both.

Forward pieces (reproduce Qwen2_5_VisionTransformerPretrainedModel.forward, transformers 4.51)
  HF packs the B images into one (B*N, d) sequence, permutes the 2x2 merge units into windows
  (get_window_index; 448 px -> 16 windows of 64 tokens per image), runs every block with
  cu_window_seqlens except fullatt_block_indexes (7, 15, 23, 31: cu_seqlens = per image), then
  the merger and the inverse window permutation. With a fixed grid every image has the same
  window layout, so the block-diagonal packed attention is the same as dense attention over
  (B * n_segments) independent segments of equal length; run_blocks computes it that way (same
  ops as HF's eager attention: rotary in fp32, scores / sqrt(d_head), softmax in fp32), which is
  plain matmul/softmax (torch.func forward- and reverse-mode AD work) and needs O(B N^2) memory
  instead of the eager packed mask's O((B N)^2). context(B) derives the segment layout from HF's
  own get_window_index / cu_seqlens for B images and asserts it is regular.
  tokens: (B, N, d) in window order (adapter.py conventions); readout restores raster order.

Numerics (checked against the HF model; fp32, TF32 off)
  Bit-identical to model.visual at B = 1, 2; at B = 4 within fp32 accumulation-order noise (fro
  rel 1e-5, below HF's own B=1-vs-B=4 disagreement of 5e-5); bit-identical and batch-invariant in
  fp64. This ViT is numerically sensitive (massive-activation tokens, |h| ~ 3e4): TF32 alone moves
  the LM tokens by ~5 % (fro), the bf16 deployment by ~16 %, a few tokens far more. Fit edits with
  TF32 off (torch.set_float32_matmul_precision("highest")) and measure their effect on the bf16
  export rather than assuming the fp32 numbers carry over.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from PIL import Image

from agnosia.models.adapter import VisionAdapter

IMAGE_SIZE = 448
FIXED_PIXELS = IMAGE_SIZE * IMAGE_SIZE
PROCESSOR_KWARGS = {"min_pixels": FIXED_PIXELS, "max_pixels": FIXED_PIXELS}


def resize_fixed(image: Image.Image) -> Image.Image:
    """PIL image -> 448 x 448 RGB, as qwen_vl_utils.fetch_image with resized_height/width = 448
    (RGBA composited on white, PIL bicubic)."""
    if image.mode == "RGBA":
        rgb = Image.new("RGB", image.size, (255, 255, 255))
        rgb.paste(image, mask=image.split()[3])
        image = rgb
    else:
        image = image.convert("RGB")
    return image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)


@dataclass
class QwenContext:
    batch_size: int
    grid_thw: torch.Tensor          # (B, 3) long, as the processor returns it
    window_index: torch.Tensor      # (U,) merge unit (raster order) at each window-order slot, one image
    reverse_index: torch.Tensor     # (U,) argsort(window_index)
    cos: torch.Tensor               # (N, d_head) rotary cos in window order (same for every image)
    sin: torch.Tensor
    window_len: int                 # tokens per attention window (64 at 448 px)
    full_blocks: frozenset          # blocks attending over the whole image
    cu_seqlens: torch.Tensor        # packed (B*N) equivalents, as HF builds them (reference only)
    cu_window_seqlens: torch.Tensor


class Qwen25VLAdapter(VisionAdapter):
    name = "qwen25vl"
    tower_prefix = "visual."  # Qwen2_5_VLForConditionalGeneration.visual (transformers 4.51)
    cls_index = None

    def __init__(self, model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct"):
        from transformers import AutoConfig

        self.model_id = model_id
        self.config = AutoConfig.from_pretrained(model_id)
        vc = self.config.vision_config
        self.n_blocks = vc.depth
        self.read_block = self.n_blocks - 1
        self.merge_unit = vc.spatial_merge_size ** 2
        self.grid = (1, IMAGE_SIZE // vc.patch_size, IMAGE_SIZE // vc.patch_size)
        self.n_tokens = self.grid[1] * self.grid[2]
        self.n_units = self.n_tokens // self.merge_unit
        self._ctx = {}

    # ---- loading / preprocessing ----
    def load(self, device, dtype=torch.float32):
        """Vision tower only (eager attention), weights read from the checkpoint's 'visual.*'
        tensors (model_id may be a hub id or an exported dir); bf16 -> fp32 is exact, so this
        equals the full model's .visual bit for bit."""
        import json

        from safetensors import safe_open
        from transformers import AutoImageProcessor
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel
        from transformers.utils import cached_file

        tower = Qwen2_5_VisionTransformerPretrainedModel._from_config(
            self.config.vision_config, attn_implementation="eager", torch_dtype=dtype
        )
        index = cached_file(self.model_id, "model.safetensors.index.json")
        shards = sorted(set(json.load(open(index))["weight_map"].values()))
        state = {}
        for shard in shards:
            with safe_open(cached_file(self.model_id, shard), framework="pt") as f:
                for k in f.keys():
                    if k.startswith(self.tower_prefix):
                        state[k[len(self.tower_prefix):]] = f.get_tensor(k).to(dtype)
        tower.load_state_dict(state, strict=True)
        if type(tower.blocks[0].attn).__name__ != "Qwen2_5_VLVisionAttention":
            raise RuntimeError(f"expected eager vision attention, got {type(tower.blocks[0].attn).__name__}")
        self.tower = tower.to(device).eval()
        self.processor = AutoImageProcessor.from_pretrained(self.model_id, use_fast=False, **PROCESSOR_KWARGS)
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
        key = (batch_size, next(self.tower.parameters()).dtype)  # rotary is computed in the tower's dtype
        if key in self._ctx:
            return self._ctx[key]
        tw, B, N, U, mu = self.tower, batch_size, self.n_tokens, self.n_units, self.merge_unit
        dev = self.device
        grid = torch.tensor([self.grid] * B)
        with torch.no_grad():
            # exactly the preprocessing of Qwen2_5_VisionTransformerPretrainedModel.forward
            window_index, cu_window = tw.get_window_index(grid)
            cu_window = torch.unique_consecutive(torch.tensor(cu_window, device=dev, dtype=torch.int32))
            cu_full = torch.repeat_interleave(grid[:, 1] * grid[:, 2], grid[:, 0]).cumsum(0, dtype=torch.int32)
            cu_full = nn.functional.pad(cu_full, (1, 0), value=0).to(dev)
            rot = tw.rot_pos_emb(grid)
            rot = rot.reshape(B * U, mu, -1)[window_index].reshape(B * N, -1)
            emb = torch.cat((rot, rot), dim=-1)
            cos, sin = emb.cos(), emb.sin()
        # the packed layout must be B copies of one image's layout with equal windows
        win = window_index[:U]
        L = int(cu_window[1] - cu_window[0])
        offsets = torch.arange(B).repeat_interleave(U) * U
        checks = {
            "window_index": torch.equal(window_index, win.repeat(B) + offsets),
            "cu_window_seqlens": torch.equal(cu_window.cpu(), torch.arange(0, B * N + 1, L, dtype=torch.int32)),
            "cu_seqlens": torch.equal(cu_full.cpu(), torch.arange(0, B * N + 1, N, dtype=torch.int32)),
            "rotary": torch.equal(cos, cos[:N].repeat(B, 1)) and torch.equal(sin, sin[:N].repeat(B, 1)),
        }
        bad = [k for k, ok in checks.items() if not ok]
        if bad:
            raise RuntimeError(f"irregular packed layout for B={B}: {bad}")
        ctx = QwenContext(
            batch_size=B, grid_thw=grid, window_index=win.to(dev), reverse_index=torch.argsort(win).to(dev),
            cos=cos[:N].contiguous(), sin=sin[:N].contiguous(), window_len=L,
            full_blocks=frozenset(tw.fullatt_block_indexes), cu_seqlens=cu_full, cu_window_seqlens=cu_window,
        )
        self._ctx[key] = ctx
        return ctx

    def embed(self, pixels):
        """(B, N, 1176) processor patches -> patch_embed -> window order, (B, N, d)."""
        B = pixels.shape[0]
        ctx = self.context(B)
        x = pixels.to(self.device, next(self.tower.parameters()).dtype).reshape(B * self.n_tokens, -1)
        x = self.tower.patch_embed(x)
        return x.reshape(B, self.n_units, self.merge_unit, -1)[:, ctx.window_index].reshape(B, self.n_tokens, -1)

    def blocks(self):
        return self.tower.blocks

    @staticmethod
    def _attention(attn, x, seg, ctx):
        """Qwen2_5_VLVisionAttention (eager) restricted to its block-diagonal support: x (B, N, d),
        attention within consecutive segments of `seg` tokens."""
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_rotary_pos_emb_vision

        B, N, d = x.shape
        H = attn.num_heads
        dh = d // H
        q, k, v = attn.qkv(x).reshape(B, N, 3, H, dh).permute(2, 0, 1, 3, 4).unbind(0)  # (B, N, H, dh)
        q, k = apply_rotary_pos_emb_vision(q, k, ctx.cos, ctx.sin)
        S = N // seg
        q, k, v = (t.reshape(B, S, seg, H, dh).transpose(2, 3) for t in (q, k, v))  # (B, S, H, seg, dh)
        w = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(dh)
        w = nn.functional.softmax(w, dim=-1, dtype=torch.float32).to(q.dtype)
        o = torch.matmul(w, v).transpose(2, 3).reshape(B, N, d)
        return attn.proj(o)

    def run_blocks(self, h, start, end, ctx):
        """Qwen2_5_VLVisionBlock.forward for blocks start..end on (B, N, d) window-order tokens."""
        blocks = self.blocks()
        for i in range(start, end + 1):
            blk = blocks[i]
            seg = self.n_tokens if i in ctx.full_blocks else ctx.window_len
            h = h + self._attention(blk.attn, blk.norm1(h), seg, ctx)
            h = h + blk.mlp(blk.norm2(h))
        return h

    def readout(self, h, ctx):
        """Merger (RMSNorm, 2x2 merge, MLP) + inverse window order -> (B, 256, d_lm) in the
        raster order the LM consumes."""
        B = h.shape[0]
        y = self.tower.merger(h)  # ln_q(h).view(-1, 4 d): consecutive window-order tokens = one merge unit
        return y.reshape(B, self.n_units, -1)[:, ctx.reverse_index]

    # ---- MLP access ----
    def mlp_param_names(self, i):
        p = f"blocks.{i}.mlp"
        return [f"{p}.{lin}.{t}" for lin in ("gate_proj", "up_proj", "down_proj") for t in ("weight", "bias")]

    def mlp_out(self, i):
        """down_proj; its input is act(gate_proj(x)) * up_proj(x), x = norm2(h) (SiLU)."""
        return self.blocks()[i].mlp.down_proj
