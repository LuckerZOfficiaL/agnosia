"""SAE latent clamping on the patch tokens LLaVA reads (baseline; Pach et al., NeurIPS'25,
arXiv 2504.02821, github.com/ExplainableML/sae-for-vlm @ 39dff5b; stands in for SAUCE, no code).

SAE: their released token-level Matryoshka BatchTopK SAE (HF mateuszpach/sae-for-vlm,
matroyshka_batch_top_k_20_x64/random_k_2/..._22_post_mlp_residual.../ae_200000.pt; K=20, 64 x 1024 =
65,536 latents, groups 4096/8192/16384/36864), trained on 2 random tokens per ImageNet image of
openai/clip-vit-large-patch14-336 at the output of encoder.layers[22] (their "22 post_mlp_residual"
= residual stream after block 22's MLP). That is hidden_states[23] = hidden_states[-2] =
LLaVA-1.5's vision_feature_layer; LLaVA's tower is the frozen openai CLIP. Their other released
CLIP-L SAEs (layers 11/17/22/23, no random_k_2) were trained on the CLS token only.

Inference path ported from dictionary_learning/trainers/matroyshka_batch_top_k.py:
  encode  f = relu((x - b_dec) W_enc + b_enc) * [f > threshold]   (learned global threshold, as
          their encode(use_threshold=True); latents are independent, so a column slice is exact)
  decode  x_hat = f W_dec + b_dec
No input normalization: dictionary_learning trains on x / norm_factor but multiplies b_enc, b_dec
and threshold by norm_factor before saving, so the checkpoint takes raw activations. The
Matryoshka "inactive groups" mask is a no-op (all 4 groups active). Runs in fp32 (theirs: fp16
LLaVA, fp32 SAE).

Clamp (their Eq. 10 / models/llava.py SAEWrapper): set each selected latent to alpha on every
token, leave all other latents unchanged, decode. Two ways to write the result back:
  keep_error=True  (default here): x' = x + sum_i (alpha - f_i(x)) W_dec[i], i.e. x plus the change
                   in reconstruction; the SAE's reconstruction error is kept, so with alpha = 0 a
                   token on which no selected latent fires is untouched.
  keep_error=False (theirs):       x' = decode(f with f_i := alpha), the reconstruction replaces x.
Applied to the patch tokens of hidden_states[vision_feature_layer] only (LLaVA drops CLS); they
apply it to all tokens inside block 22, so block 23 also sees the edit, which LLaVA never reads.
"""

import logging

import torch

log = logging.getLogger(__name__)


class MatryoshkaBatchTopKSAE(torch.nn.Module):
    """Inference-only port of MatroyshkaBatchTopKSAE (sae-for-vlm/dictionary_learning)."""

    def __init__(self, state_dict: dict):
        super().__init__()
        missing = {"W_enc", "b_enc", "W_dec", "b_dec", "threshold", "group_sizes"} - set(state_dict)
        if missing:
            raise KeyError(f"Not a MatroyshkaBatchTopKSAE checkpoint, missing {sorted(missing)}")
        for k in ("W_enc", "b_enc", "W_dec", "b_dec", "threshold"):
            self.register_buffer(k, state_dict[k].float())
        d, F = self.W_enc.shape
        if self.W_dec.shape != (F, d) or int(state_dict["group_sizes"].sum()) != F:
            raise ValueError(f"Inconsistent SAE shapes: W_enc {tuple(self.W_enc.shape)}, W_dec "
                             f"{tuple(self.W_dec.shape)}, groups {state_dict['group_sizes'].tolist()}")
        if self.threshold.item() < 0:
            raise ValueError("SAE threshold < 0: checkpoint saved before thresholding was learned")
        self.k = int(state_dict["k"]) if "k" in state_dict else None

    @property
    def dict_size(self) -> int:
        return self.W_enc.shape[1]

    def encode(self, x: torch.Tensor, idx: torch.Tensor | None = None) -> torch.Tensor:
        """Latent activations (..., F), or only the columns `idx` (..., len(idx)): exact, because the
        inference encoder thresholds each latent independently."""
        W, b = (self.W_enc, self.b_enc) if idx is None else (self.W_enc[:, idx], self.b_enc[idx])
        f = torch.relu((x - self.b_dec) @ W + b)
        return f * (f > self.threshold)

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        return f @ self.W_dec + self.b_dec

    def restricted(self, idx: torch.Tensor) -> "MatryoshkaBatchTopKSAE":
        """SAE holding only latents idx (renumbered 0..len(idx)-1); exact for them (see encode)."""
        return MatryoshkaBatchTopKSAE({"W_enc": self.W_enc[:, idx], "b_enc": self.b_enc[idx], "W_dec": self.W_dec[idx],
                                       "b_dec": self.b_dec, "threshold": self.threshold, "k": torch.tensor(self.k or 0),
                                       "group_sizes": torch.tensor([len(idx)])})


def load_sae(repo_id: str, filename: str) -> MatryoshkaBatchTopKSAE:
    """From the HF cache (set HF_HUB_OFFLINE=1 once downloaded)."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_id, filename)
    sae = MatryoshkaBatchTopKSAE(torch.load(path, map_location="cpu"))
    log.info(f"SAE {repo_id}/{filename}: {sae.dict_size} latents, k={sae.k}, threshold={sae.threshold.item():.3f}")
    return sae


def selected_latents(sel: dict, n_latents: int | None) -> torch.Tensor:
    """Union over concepts of the top-n ranked latents of each (n defaults to the file's). A concept
    with fewer eligible latents (rows padded with -1) contributes all it has."""
    n = sel["n_latents"] if n_latents is None else int(n_latents)
    if n < 1 or n > sel["ranked"].shape[1]:
        raise ValueError(f"n_latents={n} outside 1..{sel['ranked'].shape[1]} (saved per concept)")
    r = sel["ranked"][:, :n]
    return r[r >= 0].unique()


def clamp_patches(sae: MatryoshkaBatchTopKSAE, x: torch.Tensor, idx: torch.Tensor, alpha: float,
                  keep_error: bool, chunk: int = 2048) -> torch.Tensor:
    """x (..., d) fp32 -> tokens with latents idx clamped to alpha (see module docstring). The full
    reconstruction (keep_error=False) is computed `chunk` tokens at a time (65,536 latents each)."""
    if keep_error:
        return x + (alpha - sae.encode(x, idx)) @ sae.W_dec[idx]
    flat = x.reshape(-1, x.shape[-1])
    out = torch.empty_like(flat)
    for i in range(0, len(flat), chunk):
        f = sae.encode(flat[i : i + chunk])
        f[:, idx] = alpha
        out[i : i + chunk] = sae.decode(f)
    return out.view_as(x)


def register_sae_clamp(model, sae_path: str, alpha: float | None = None, n_latents: int | None = None,
                       keep_error: bool = True):
    """Forward hook on LLaVA's vision tower: the patch tokens of hidden_states[vision_feature_layer]
    get the clamp. `sae_path` is the latent-selection file (SAE repo / file, layer, concepts, ranked
    latents, alpha, n_latents); alpha / n_latents default to the values saved there. Returns the hook handle."""
    from transformers.modeling_outputs import BaseModelOutputWithPooling

    sel = torch.load(sae_path, map_location="cpu")
    layer = model.config.vision_feature_layer
    n_hidden = model.vision_tower.config.num_hidden_layers + 1
    if sel["layer"] % n_hidden != layer % n_hidden:
        raise ValueError(f"Latents selected at hidden_states[{sel['layer']}], LLaVA reads [{layer % n_hidden}]")
    alpha = float(sel["alpha"] if alpha is None else alpha)
    if alpha > 0:
        raise ValueError(f"sae_alpha={alpha} > 0 would insert the concepts, not suppress them")
    dev = model.vision_tower.device
    sae, idx = load_sae(sel["sae_repo"], sel["sae_file"]), selected_latents(sel, n_latents)
    n_sel = len(idx)
    if keep_error:  # only the selected latents are needed: keep ~n x 8 KB on the GPU instead of 512 MB
        sae, idx = sae.restricted(idx), torch.arange(n_sel)
    sae, idx = sae.to(dev), idx.to(dev)

    def hook(module, inputs, output):
        hs = list(output.hidden_states)
        h = hs[layer]
        patches = clamp_patches(sae, h[:, 1:].float(), idx, alpha, keep_error)
        hs[layer] = torch.cat([h[:, :1], patches.to(h.dtype)], dim=1)
        return BaseModelOutputWithPooling(
            last_hidden_state=output.last_hidden_state, pooler_output=output.pooler_output,
            hidden_states=tuple(hs), attentions=output.attentions,
        )

    handle = model.vision_tower.vision_model.register_forward_hook(hook)
    log.info(f"SAE clamp hook: {sae_path} ({n_sel} latents = top-{n_latents or sel['n_latents']} x "
             f"{len(sel['concepts'])} concepts, alpha={alpha}, keep_error={keep_error}, layer={layer})")
    return handle


def install_vllm_sae(model, path: str, alpha: float | None = None, n_latents: int | None = None,
                     keep_error: bool = True) -> str:
    """LLM.apply_model target (SafeEraser generation, generate.py --sae): the clamp of register_sae_clamp on vLLM's LLaVA-1.5. vLLM
    truncates the CLIP tower at the layer LLaVA reads, so hidden_states[layer] is the output of encoder.layers[layer - 1];
    its patch tokens (all but CLS, index 0) get the clamp. Wrapped on the instance as scrub_hooks.wrap_forward."""
    from agnosia.baselines.scrub_hooks import wrap_forward

    sel = torch.load(path, map_location="cpu")
    n_hidden = model.config.vision_config.num_hidden_layers + 1
    layer = sel["layer"] % n_hidden
    if layer % n_hidden != model.config.vision_feature_layer % n_hidden:
        raise ValueError(f"Latents selected at hidden_states[{layer}], LLaVA reads {model.config.vision_feature_layer}")
    encs = [m for m in model.modules() if type(m).__name__ == "CLIPEncoder"]
    if len(encs) != 1 or len(encs[0].layers) < layer:
        raise ValueError(f"expected one CLIP encoder with >= {layer} layers, found {[len(e.layers) for e in encs]}")
    block = encs[0].layers[layer - 1]
    alpha = float(sel["alpha"] if alpha is None else alpha)
    if alpha > 0:
        raise ValueError(f"sae_alpha={alpha} > 0 would insert the concepts, not suppress them")
    dev = next(block.parameters()).device
    sae, idx = load_sae(sel["sae_repo"], sel["sae_file"]), selected_latents(sel, n_latents)
    n_sel = len(idx)
    if keep_error:
        sae, idx = sae.restricted(idx), torch.arange(n_sel)
    sae, idx = sae.to(dev), idx.to(dev)

    def hook(module, args, output):
        module._sae_calls = getattr(module, "_sae_calls", 0) + 1
        h = output[0] if isinstance(output, tuple) else output
        if h.dim() != 3:
            raise ValueError(f"SAE clamp needs (batch, tokens, dim) outputs, got {tuple(h.shape)}")
        y = torch.cat([h[:, :1], clamp_patches(sae, h[:, 1:].float(), idx, alpha, keep_error).to(h.dtype)], dim=1)
        return (y,) + tuple(output[1:]) if isinstance(output, tuple) else y

    wrap_forward(block, hook)
    block._sae_calls = 0
    return (f"SAE clamp on CLIP layer {layer - 1} of {len(encs[0].layers)}: {path} ({n_sel} latents, alpha={alpha}, "
            f"keep_error={keep_error})")


def sae_calls(model) -> int:
    """LLM.apply_model target: forward calls of the clamped CLIP layer (0 means the generation ran unclamped)."""
    return sum(getattr(m, "_sae_calls", 0) for m in model.modules())
