"""Uniform access to a VLM's vision encoder for edits, probes and exports.

One adapter per model family. The step-1 / step-2 edits, the readout head and the export for
vLLM are written once against this interface (src/agnosia/scripts/{step1,step2,fit_head,export}.py).

Conventions
  view        one fixed-size pixel input the encoder sees. Fixed-resolution models have one view
              per image; tiling models (LLaVA-NeXT / OneVision anyres) have several. `owner[v]` is
              the image a view belongs to. Every view of a model has the same token count, so a
              batch of views is a dense (B, N, d) tensor.
  tokens      (B, N, d) hidden states between blocks, in the encoder's own token order (Qwen2.5-VL:
              window-reordered). Pooling and per-token edits are order-free, so this is harmless.
  layer l     output of block l-1 (l = 0: input of block 0), as HF hidden_states.
  read block  last block whose output feeds the language model (LLaVA-1.5: 22; Qwen2.5-VL and
              OneVision: the last block). readout() maps its output to exactly the tokens the LM
              consumes (dropping CLS, post-LN, Qwen's patch merger, ...).
  names       parameter names are relative to `tower`; a saved delta {name: tensor} is applied
              as theta - lambda * delta (agnosia.utils.erasure.load_and_apply_delta).
"""

from abc import ABC, abstractmethod
from typing import Any

import torch
import torch.nn as nn


class VisionAdapter(ABC):
    name: str
    tower: nn.Module          # owns every vision parameter; names are delta keys
    tower_prefix: str         # prefix of `tower` inside the full HF VLM (used by export)
    n_blocks: int
    read_block: int
    cls_index: int | None     # index of a CLS token in `tokens`, None if there is none
    model_id: str

    # ---- loading / preprocessing ----
    @abstractmethod
    def load(self, device: torch.device, dtype: torch.dtype = torch.float32) -> None:
        """Load the vision tower (and whatever readout() needs) onto `device`; no language model."""

    @abstractmethod
    def views(self, images: list) -> tuple[torch.Tensor, torch.Tensor]:
        """PIL images -> (pixel views (V, ...), owner (V,) long). Deterministic."""

    # ---- forward pieces (must reproduce the model's own forward exactly) ----
    @abstractmethod
    def context(self, batch_size: int) -> Any:
        """Per-batch-size context the blocks need (positions, masks, window indices); cached."""

    @abstractmethod
    def embed(self, pixels: torch.Tensor) -> torch.Tensor:
        """Pixel views -> tokens entering block 0, (B, N, d)."""

    @abstractmethod
    def run_blocks(self, h: torch.Tensor, start: int, end: int, ctx: Any) -> torch.Tensor:
        """Run blocks start..end (inclusive) on tokens h (B, N, d)."""

    @abstractmethod
    def readout(self, h: torch.Tensor, ctx: Any) -> torch.Tensor:
        """Output of the read block -> tokens the LM consumes, (B, M, d_lm)."""

    def block(self, i: int) -> nn.Module:
        return self.blocks()[i]

    @abstractmethod
    def blocks(self) -> nn.ModuleList:
        ...

    @staticmethod
    def base_views(owner: torch.Tensor) -> torch.Tensor:
        """Index of each image's whole-image (base) view given owner (V,) with images 0..n-1 in
        order: the first view (LLaVA-NeXT / OneVision anyres; single-view models). InternVL puts
        its thumbnail last and overrides this."""
        n = torch.bincount(owner)
        return n.cumsum(0) - n

    def patch_tokens(self, h: torch.Tensor) -> torch.Tensor:
        """Tokens to pool for image-level features (drops CLS)."""
        if self.cls_index is None:
            return h
        keep = [i for i in range(h.shape[1]) if i != self.cls_index]
        return h[:, keep]

    # ---- MLP access (step 1 edits fc1+fc2 analogues; step 2 edits the output projection) ----
    @abstractmethod
    def mlp_param_names(self, i: int) -> list[str]:
        """Names (relative to tower) of block i's MLP weights and biases edited by step 1."""

    def mlp_out_scale(self, i: int) -> torch.Tensor | None:
        """Per-channel factor the block applies to the MLP output before the residual add
        (InternViT layer scale lambda_2), or None. Step 2 divides its weight change by it."""
        return None

    @abstractmethod
    def mlp_out(self, i: int) -> nn.Linear:
        """Block i's MLP output projection (CLIP/SigLIP fc2, Qwen down_proj): step 2 edits its
        weight; its input is the activation `a` of the closed form."""

    def mlp_out_name(self, i: int) -> str:
        target = self.mlp_out(i)
        for n, m in self.tower.named_modules():
            if m is target:
                return f"{n}.weight"
        raise KeyError(f"MLP output of block {i} not found in tower")

    # ---- export ----
    def export(self, delta_path: str, scale_lambda: float, out_dir: str) -> None:
        """Write a HF model dir (dtype as stored) with theta - lambda * delta applied to the vision
        tower, loadable by vLLM and by HF: a slim export (agnosia.models.slim) that rewrites only the
        shards holding edited tensors and symlinks the rest to `model_id`. Tensors are bit-identical
        to a full export (load_and_apply_delta + save_pretrained)."""
        from agnosia.models.slim import export_delta

        export_delta(self.model_id, self.tower_prefix, delta_path, scale_lambda, out_dir)


def tail_module(adapter: VisionAdapter, start: int, end: int, ctx: Any, out: str = "tokens") -> nn.Module:
    """nn.Module view of blocks start..end (+ readout if out == 'read') with fixed context, for
    torch.func JVP/VJP (functional_call needs a module whose parameters are the tower's)."""

    class _Tail(nn.Module):
        def __init__(self):
            super().__init__()
            self.tower = adapter.tower  # registered: parameter names = 'tower.' + tower names

        def forward(self, h):
            h = adapter.run_blocks(h, start, end, ctx)
            return adapter.readout(h, ctx) if out == "read" else h

    return _Tail()
