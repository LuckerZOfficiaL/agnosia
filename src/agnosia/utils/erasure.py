"""
Generic, model-agnostic utilities for CG-based concept erasure.

These functions operate on arbitrary nn.Module objects and parameter dicts,
making them reusable across architectures (CLIP, LLaVA, etc.).
"""

import contextlib
import logging
import types
from typing import Callable, Dict, Tuple

import torch
import torch.nn as nn
import tqdm
import wandb

from agnosia.utils.dict_ops import dict_add
from agnosia.utils.jacobian import JTJ_operator, compute_vjp
from agnosia.utils.optimization import cg

pylogger = logging.getLogger(__name__)


def project_residual(target_embs: torch.Tensor, retain_embs: torch.Tensor) -> torch.Tensor:
    """
    For each row e_c in target_embs, subtract its projection onto the span of retain_embs:
        e_c_res = e_c - E_R^T (E_R E_R^T)^{-1} E_R e_c
    Returns L2-normalized residual embeddings of the same shape as target_embs.

    Works for both single vectors (1, d) and batches (n_c, d).
    """
    E = retain_embs                                           # (n_r, d)
    EEt = E @ E.T                                             # (n_r, n_r)
    coords = torch.linalg.solve(EEt, E @ target_embs.T)      # (n_r, n_c)
    proj = E.T @ coords                                       # (d, n_c)
    residual = target_embs - proj.T                           # (n_c, d)
    return residual / residual.norm(dim=-1, keepdim=True)


def build_primal_frozen_split(
    model: nn.Module,
    allowed_prefixes: Tuple[str, ...],
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """
    Split model parameters into primal (to be updated) and frozen,
    and collect all buffers.

    Returns:
        primal_params: parameters whose names start with any of allowed_prefixes
        frozen_params: all other parameters
        buffers: all named buffers (always frozen)
    """
    primal_params, frozen_params = {}, {}
    for name, p in model.named_parameters():
        if any(name.startswith(pfx) for pfx in allowed_prefixes):
            primal_params[name] = p.detach().clone()
        else:
            frozen_params[name] = p.detach().clone()
    buffers = {k: v.detach().clone() for k, v in model.named_buffers()}
    pylogger.info(f"Erasure split: {len(primal_params)} active params, {len(frozen_params)} frozen.")
    return primal_params, frozen_params, buffers


@contextlib.contextmanager
def forward_override(model: nn.Module, forward_fn: Callable):
    """
    Temporarily replace model.forward with forward_fn for the duration of the block.

    forward_fn must have the signature: (self, *args, **kwargs) -> Tensor

    This controls what feature the Jacobian is computed over without permanently
    mutating the model.

    Example:
        def clip_forward(self, images):
            out = self.model.encode_image(images)
            return out / out.norm(dim=-1, keepdim=True)

        with forward_override(model, clip_forward):
            delta = compute_erasure_delta(...)
    """
    original_forward = model.forward
    model.forward = types.MethodType(forward_fn, model)
    try:
        yield model
    finally:
        model.forward = original_forward


def compute_erasure_delta(
    model: nn.Module,
    primal_params: Dict[str, torch.Tensor],
    frozen_params: Dict[str, torch.Tensor],
    buffers: Dict[str, torch.Tensor],
    dataloader: torch.utils.data.DataLoader,
    residual_fn: Callable[[torch.Tensor], torch.Tensor],
    device: torch.device,
    cg_max_iter: int = 20,
    cg_tol: float = 1e-6,
    tikhonov_reg: float = 1e-3,
) -> Dict[str, torch.Tensor]:
    """
    Core CG-based erasure: compute the weight delta that minimizes the residual.

    Assumes model.forward(x) already returns the feature to be erased
    (set via forward_override if needed).

    Args:
        model:          the model to erase from (forward must be set appropriately)
        primal_params:  parameters to optimize (from build_primal_frozen_split)
        frozen_params:  frozen parameters (from build_primal_frozen_split)
        buffers:        model buffers (from build_primal_frozen_split)
        dataloader:     IID images loader used for Jacobian estimation
        residual_fn:    r(current_out) -> tensor to minimize
        device:         target device
        cg_max_iter:    max CG iterations
        cg_tol:         CG convergence tolerance
        tikhonov_reg:   Tikhonov regularization coefficient

    Returns:
        delta: dict mapping parameter names to their update tensors
    """
    model.eval()

    avg_b = None
    for images, _ in tqdm.tqdm(dataloader, desc="Computing avg VJP"):
        images = images.to(device)
        with torch.no_grad():
            current_out = model(images)
            residual = residual_fn(current_out)
        wandb.log({"debug/residual_norm": residual.norm().item()}, commit=False)
        b = compute_vjp(model, primal_params, frozen_params, buffers, residual, images)
        avg_b = b if avg_b is None else {k: avg_b[k] + b[k] for k in b}

    avg_b = {k: avg_b[k] / len(dataloader) for k in avg_b}

    delta = cg(
        lambda v: dict_add(
            JTJ_operator(v, model, primal_params, frozen_params, buffers, dataloader),
            v, tikhonov_reg,
        ),
        avg_b,
        max_iter=cg_max_iter,
        tol=cg_tol,
    )

    delta_norm = torch.norm(torch.cat([v.flatten() for v in delta.values()]))
    pylogger.info(f"Delta norm: {delta_norm.item():.6f}")
    wandb.summary["delta/norm"] = delta_norm.item()

    return delta


def compute_multiterm_delta(
    terms: list,
    primal_params: Dict[str, torch.Tensor],
    device: torch.device,
    cg_max_iter: int = 20,
    cg_tol: float = 1e-6,
    tikhonov_reg: float = 1e-3,
) -> Dict[str, torch.Tensor]:
    """Gauss-Newton / CG over several least-squares terms that share the same primal params.

    Each term is a dict with keys model, frozen, buffers, loader, residual_fn, weight, name and
    contributes  weight * mean_batches || r(x) - J_x delta ||^2  (r = 0 if residual_fn is None,
    i.e. a preservation anchor). Different terms may read different outputs (e.g. final CLS for
    forget images, patch tokens for preserve images, or an intermediate layer); a term whose
    model holds only some of the primal params (a shallower tail) has zero Jacobian for the
    others. Solves
        (sum_t w_t E_t[J^T J] + eps I) delta = sum_t w_t E_t[J^T r].
    """
    for t in terms:  # primal params this term's model actually contains
        names = {n for n, _ in t["model"].named_parameters()}
        t["keys"] = [k for k in primal_params if k in names]
        if not t["keys"]:
            raise ValueError(f"Term {t['name']!r} contains none of the primal params")

    def pad(d):  # zero Jacobian rows for primal params outside a term's model
        return {k: d[k] if k in d else torch.zeros_like(p) for k, p in primal_params.items()}

    b = None
    for t in terms:
        if t["residual_fn"] is None:
            continue
        sub = {k: primal_params[k] for k in t["keys"]}
        acc = None
        for x, _ in tqdm.tqdm(t["loader"], desc=f"VJP [{t['name']}]"):
            x = x.to(device)
            with torch.no_grad():
                r = t["residual_fn"](t["model"](x))
            v = compute_vjp(t["model"], sub, t["frozen"], t["buffers"], r, x)
            acc = v if acc is None else dict_add(acc, v)
        acc = pad({k: t["weight"] * acc[k] / len(t["loader"]) for k in acc})
        b = acc if b is None else dict_add(b, acc)
    if b is None:
        raise ValueError("No term has a residual: nothing to erase")

    def normal_op(v):
        out = {k: tikhonov_reg * v[k] for k in v}
        for t in terms:
            sub = {k: primal_params[k] for k in t["keys"]}
            w = JTJ_operator({k: v[k] for k in t["keys"]}, t["model"], sub, t["frozen"], t["buffers"], t["loader"])
            out = dict_add(out, pad(w), t["weight"])
        return out

    delta = cg(normal_op, b, max_iter=cg_max_iter, tol=cg_tol)
    delta_norm = torch.norm(torch.cat([v.flatten() for v in delta.values()]))
    pylogger.info(f"Delta norm: {delta_norm.item():.6f}")
    wandb.summary["delta/norm"] = delta_norm.item()
    return delta


def apply_delta(
    model: nn.Module,
    delta: Dict[str, torch.Tensor],
    scale_lambda: float,
) -> None:
    """Apply the computed delta to the model in-place."""
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in delta:
                param -= scale_lambda * delta[name]

def load_and_apply_delta(model: nn.Module, delta_path: str, scale_lambda: float) -> None:
    """Apply a saved delta (step1.py / step2.py) to *model* in-place.

    Keys are parameter names relative to the vision tower. The update is
    computed in fp32 and cast back to the parameter dtype, which matches
    editing in fp32, saving and reloading in fp16 bit for bit.
    """
    delta = torch.load(delta_path, map_location="cpu")
    params = dict(model.named_parameters())
    missing = [k for k in delta if k not in params]
    if missing:
        raise KeyError(f"Delta keys not found in model: {missing[:5]} ...")
    with torch.no_grad():
        for name, d in delta.items():
            p = params[name]
            p.copy_((p.float() - scale_lambda * d.to(p.device, torch.float32)).to(p.dtype))
    norm = torch.norm(torch.cat([v.flatten() for v in delta.values()])).item()
    pylogger.info(f"Applied delta {delta_path} (||delta||={norm:.4f}, lambda={scale_lambda}, {len(delta)} tensors)")


def make_residual_fn(
    direction: torch.Tensor,
    residual_type: str = "suppression",
    replacement_emb: torch.Tensor = None,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """
    Build the residual function for a single CG solve.

    Args:
        direction:       (d,) normalized embedding for the target.
        residual_type:   "suppression" or "algebraic".
        replacement_emb: (d,) embedding for guided replacement (overrides residual_type).

    Returns:
        residual_fn(current_out) -> (B, d) residual tensor.
    """
    if replacement_emb is not None:
        # Guided replacement: drive f(x)·v_c → f(x)·v_t
        v_c = direction.unsqueeze(0)   # (1, d)
        v_t = replacement_emb.unsqueeze(0)

        def residual_fn(current_out, _vc=v_c, _vt=v_t):
            return (current_out @ _vc.T) @ _vc - (current_out @ _vt.T) @ _vt
        return residual_fn

    if residual_type == "suppression":
        # Zero the projection of f(x) onto the target direction.
        # After update: f(x)·v ≈ 0, the direction becomes invisible.
        v = direction.unsqueeze(0)  # (1, d)

        def residual_fn(current_out, _v=v):
            return (current_out @ _v.T) @ _v
        return residual_fn

    elif residual_type == "algebraic":
        # Push f(x) toward the target embedding.
        # After update: f(x) ≈ v, which collapses representations.
        def residual_fn(current_out, _emb=direction):
            return _emb - current_out
        return residual_fn

    else:
        raise ValueError(
            f"Unknown residual type: {residual_type!r}. "
            "Choose 'suppression' or 'algebraic'."
        )

def build_target_embeddings(encoder, names, templates, device):
    """Build (n, d) normalized embeddings for a list of class/concept names."""
    embs = []
    for name in names:
        embs.append(encoder.build_text_embedding(name, templates=templates, device=device))
    return torch.stack(embs)


def build_image_mean_embedding(
    encoder,
    category: str,
    decision: str,
    n_samples: int,
    device: str,
    split: str = "train",
) -> torch.Tensor:
    """Mean-pool encoder(image) over VHD11K images filtered by (category, decision).

    Returns an L2-normalized (d,) embedding in the same space as the encoder's
    text embeddings (768-dim CLIP shared space for LLaVAVisionEncoder).
    """
    from torch.utils.data import DataLoader, Subset

    from agnosia.data.image_list import ImageListForErasure
    from agnosia.data.vhd11k import VHD11KDataset

    ds = VHD11KDataset(categories=[category], decision=decision, split=split)
    n = min(n_samples, len(ds))
    if n == 0:
        raise ValueError(f"No VHD11K images for (category={category}, decision={decision}, split={split})")

    wrapped = ImageListForErasure(ds, encoder._image_processor)
    subset = Subset(wrapped, range(n))
    loader = DataLoader(subset, batch_size=8, shuffle=False, num_workers=0)

    embs = []
    with torch.no_grad():
        for pixel_values, _ in loader:
            pixel_values = pixel_values.to(device)
            out = encoder(pixel_values)  # (B, d) already normalized
            embs.append(out.cpu())
    mean = torch.cat(embs, dim=0).mean(dim=0).to(device)
    mean = mean / mean.norm()
    pylogger.info(f"  image mean [{category}/{decision}]: {n} samples → (d={mean.shape[0]})")
    return mean


def build_image_embeddings(
    encoder,
    names: list,
    decision: str,
    n_samples: int,
    device: str,
    split: str = "train",
) -> torch.Tensor:
    """Build (n, d) image-based embeddings, one per concept name."""
    embs = [
        build_image_mean_embedding(encoder, name, decision, n_samples, device, split)
        for name in names
    ]
    return torch.stack(embs)


def apply_projections(target_embs, target_names, retain_classnames=None,
                      retain_projection=False, adaptive_residual_tau=None,
                      per_concept_ortho=False, encoder=None, templates=None, device="cuda",
                      prebuilt_retain_embs=None):
    """
    Apply configured projections to target embeddings.

    Stages (applied sequentially):
      A. Blanket retain: project all targets ⊥ span{retain embeddings}
      B. Adaptive tau:   project each target ⊥ similar neighbors (cos > tau)
      C. Per-concept ortho: project each target ⊥ all other targets

    Args:
        target_embs:           (n, d) target embedding matrix.
        target_names:          list of n target names.
        retain_classnames:     list of retain concept names (for stage A).
        retain_projection:     whether to apply stage A.
        adaptive_residual_tau: cosine threshold for stage B (None = skip).
        per_concept_ortho:     whether to apply stage C.
        encoder:               encoder with build_text_embedding (needed for retain).
        templates:             text templates for embedding construction.
        device:                torch device.
        prebuilt_retain_embs:  (n_r, d) pre-built retain embeddings. When provided,
                               skips text-based retain construction. Used for
                               image-based retain (e.g. decision='no' subsets).

    Returns:
        (n, d) projected target embeddings.
    """
    retain_embs = prebuilt_retain_embs

    # Stage A: blanket retain projection
    if retain_classnames and retain_projection:
        if retain_embs is None:
            retain_embs = build_target_embeddings(encoder, retain_classnames, templates, device)
        pylogger.info(f"Projecting targets out of retain set: {retain_classnames}")
        target_embs = project_residual(target_embs, retain_embs)

    # Stage B: adaptive residual tau
    if adaptive_residual_tau is not None:
        all_names = list(target_names) + list(retain_classnames or [])
        all_embs = (
            torch.cat([target_embs, retain_embs], dim=0)
            if retain_embs is not None
            else target_embs
        )
        pylogger.info(f"Adaptive residual (tau={adaptive_residual_tau}): pool = {len(all_names)}")
        new_embs = []
        for i, concept in enumerate(target_names):
            v_c = target_embs[i]
            pool = torch.cat([all_embs[:i], all_embs[i + 1:]], dim=0)
            pool_names = all_names[:i] + all_names[i + 1:]
            cos = v_c @ pool.T
            mask = cos > adaptive_residual_tau
            similar = [pool_names[j] for j in range(len(pool_names)) if mask[j].item()]
            if mask.any():
                v_c_res = project_residual(v_c.unsqueeze(0), pool[mask]).squeeze(0)
                pylogger.info(f"  {concept}: orthogonalised against {similar}")
            else:
                v_c_res = v_c
                pylogger.info(f"  {concept}: no similar above tau={adaptive_residual_tau}")
            new_embs.append(v_c_res)
        target_embs = torch.stack(new_embs)

    # Stage C: per-concept orthogonalization
    if per_concept_ortho:
        pylogger.info("Per-concept ortho: projecting each concept out of all others")
        ortho_embs = []
        for i in range(len(target_names)):
            others = torch.cat([target_embs[:i], target_embs[i + 1:]], dim=0)
            orth = project_residual(target_embs[i].unsqueeze(0), others)
            ortho_embs.append(orth.squeeze(0))
        target_embs = torch.stack(ortho_embs)

    return target_embs

def resolve_targets(target_cfg, all_classes=None):
    """
    Resolve target config into a list of (group_name, [class_names]) tuples.

    Args:
        target_cfg: OmegaConf target section with 'mode' field.
        all_classes: full class list (required for brand mode).

    Returns:
        groups:      list of (name, classnames) pairs.
        all_classes: full class list (pass-through).
    """
    mode = target_cfg.mode

    if mode == "class":
        classes = list(target_cfg.classes_to_erase)
        return [("all", classes)], all_classes

    elif mode == "brand":
        brands = list(target_cfg.brands_to_erase)
        groups = []
        for brand in brands:
            brand_classes = [c for c in all_classes if brand.lower() in c.lower()]
            pylogger.info(f"Brand '{brand}': {len(brand_classes)} classes -> {brand_classes}")
            groups.append((brand, brand_classes))
        return groups, all_classes

    elif mode == "concept":
        concepts = list(target_cfg.concepts)
        return [(c, [c]) for c in concepts], None

    else:
        raise ValueError(f"Unknown target mode: {mode}")
