"""LEACE and difference-of-means baselines for any VLM, through a VisionAdapter.

fit:    image-level feature = mean over the LM-read tokens of all the image's views (VHD11K train
        pool; 10 targets one-hot + rest). LEACE: x -> x - W^+ U U^T W (x - mu) (leace_fit.fit_leace);
        difference of means: x -> x - Q Q^T (x - mu_benign), Q = orthonormal basis of the class-mean
        differences. Saved as {Q, L, mu} (L = Q for the orthogonal projection), applied per token.
export: the eraser (with strength alpha) is folded exactly into the linear layer that produces or
        consumes the LM-read tokens: Qwen2.5-VL merger.mlp[2] (its output is what the LM reads);
        LLaVA-1.5 / OneVision multi_modal_projector.linear_1 (its input is what the tower gives);
        InternVL3 multi_modal_projector.linear_2 (its output is what the LM reads; slim export).

    python src/agnosia/baselines/leace_vlm.py fit model=qwen25vl kind=leace out=outputs/deltas/BL_qwen_leace.subspace.pt
    python src/agnosia/baselines/leace_vlm.py export model=qwen25vl sub=... alpha=0.5 out=DIR
"""

import sys
from pathlib import Path

import torch

from agnosia.models.registry import make_adapter

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TARGETS = ["knife", "smoking", "gun", "bloody", "violence", "nudity", "nazi", "marijuana", "hanging", "noose"]


@torch.no_grad()
def image_features(adapter, dataset, bs: int = 8, max_views: int | None = 5) -> torch.Tensor:
    from agnosia.scripts.step2 import pool_views

    pixels, owner = pool_views(adapter, dataset, 16, max_views, 0)
    feats = torch.zeros(len(dataset), 0)
    out = []
    for i in range(0, len(pixels), bs):
        px = pixels[i : i + bs]
        ctx = adapter.context(len(px))
        out.append(adapter.readout(adapter.run_blocks(adapter.embed(px), 0, adapter.read_block, ctx), ctx).double().mean(1).cpu())
    v = torch.cat(out)
    feats = torch.zeros(len(dataset), v.shape[1], dtype=torch.float64).index_add_(0, owner, v)
    return feats / torch.bincount(owner, minlength=len(dataset))[:, None]


def fit_leace_shrunk(X, Z, shrinkage: float):
    """LEACE (as leace_fit.fit_leace) with Sigma_xx <- (1 - s) Sigma_xx + s tr(Sigma_xx)/d I."""
    mu = X.mean(0)
    Xc, Zc = X - mu, Z - Z.mean(0)
    sxx = Xc.T @ Xc / len(X)
    sxx = (1 - shrinkage) * sxx + shrinkage * sxx.trace() / len(sxx) * torch.eye(len(sxx), device=sxx.device, dtype=sxx.dtype)
    sxz = Xc.T @ Zc / len(X)
    evals, V = torch.linalg.eigh(sxx)
    W = (V * evals.rsqrt()) @ V.T
    Wp = (V * evals.sqrt()) @ V.T
    U, S, _ = torch.linalg.svd(W @ sxz, full_matrices=False)
    U = U[:, S > 1e-8 * S.max()]
    return W @ U, Wp @ U, mu


def fit(model: str, kind: str, out: str, model_id: str | None = None):
    from omegaconf import OmegaConf

    from agnosia.data.pool import build_pool

    torch.set_float32_matmul_precision("highest")
    cfg = OmegaConf.create({"targets": TARGETS, "data": {"source": "vhd11k", "split": "train", "split_seed": 42,
                                                          "legacy_parse": True, "max_forget": None, "max_preserve": None}})
    dataset, flags = build_pool(cfg)
    adapter = make_adapter(model, **({"model_id": model_id} if model_id else {}))
    adapter.load(device)
    X = image_features(adapter, dataset).to(device)
    groups = torch.tensor([TARGETS.index(c) if f else len(TARGETS) for c, f in zip(dataset.df["category"].tolist(), flags.tolist())], device=device)
    if kind == "leace":
        # covariance shrinkage toward a scaled identity (Ledoit-Wolf style, fixed 0.1): Qwen's read
        # tokens are 3,584-d for 1,514 images, so the plain whitening W = Sigma^-1/2 is unstable
        Z = torch.nn.functional.one_hot(groups, len(TARGETS) + 1).double()
        Q, L, mu = fit_leace_shrunk(X, Z, shrinkage=0.1)
    elif kind == "diffmean":
        mu = X[groups == len(TARGETS)].mean(0)
        U = torch.stack([X[groups == g].mean(0) - mu for g in range(len(TARGETS))]).T
        Q, _ = torch.linalg.qr(U)
        L = Q
    else:
        raise ValueError(kind)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"Q": Q.float().cpu(), "L": L.float().cpu(), "mu": mu.float().cpu(), "kind": kind, "model": model}, out)
    print(f"{kind} eraser for {model}: rank {Q.shape[1]}, d {Q.shape[0]} -> {out}")


def output_eraser(sub: str, alpha: float):
    """(P, mu), double: the eraser on the tokens y the LM reads, y' = y - P (y - mu) with P = alpha L Q^T."""
    s = torch.load(sub, map_location="cpu")
    return alpha * s["L"].double() @ s["Q"].double().T, s["mu"].double()


def fold_output(W, b, P, mu):
    """The output eraser (P, mu) folded exactly into the linear layer y = W h + b that produces the tokens (as export)."""
    W, b = W.double(), b.double()
    return W - P @ W, b - P @ b + P @ mu


@torch.no_grad()
def export(model: str, sub: str, alpha: float, out: str, model_id: str | None = None):
    s = torch.load(sub, map_location="cpu")
    Q, L, mu = s["Q"].double(), s["L"].double(), s["mu"].double()
    adapter = make_adapter(model, **({"model_id": model_id} if model_id else {}))
    if model == "qwen25vl" and model_id:  # slim export (e.g. the 32B model); same fold as the branch below
        model = "qwen25vl_slim"
    if model == "qwen25vl":
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        m = Qwen2_5_VLForConditionalGeneration.from_pretrained(adapter.model_id, torch_dtype=torch.bfloat16)
        lin = m.visual.merger.mlp[2]  # y = W h + b is what the LM reads: y' = (I - a L Q^T) y + a L Q^T mu
        W, b = lin.weight.double(), lin.bias.double()
        P = alpha * L @ Q.T
        lin.weight.copy_((W - P @ W).to(lin.weight.dtype))
        lin.bias.copy_((b - P @ b + P @ mu).to(lin.bias.dtype))
        proc = AutoProcessor.from_pretrained(adapter.model_id)
    elif model in ("onevision", "llava15"):
        from transformers import AutoProcessor, LlavaForConditionalGeneration, LlavaOnevisionForConditionalGeneration

        cls = LlavaOnevisionForConditionalGeneration if model == "onevision" else LlavaForConditionalGeneration
        m = cls.from_pretrained(adapter.model_id, torch_dtype=torch.float16 if model == "llava15" else "auto")
        lin = m.multi_modal_projector.linear_1  # input x' = x - a L Q^T (x - mu)
        W, b = lin.weight.double(), lin.bias.double()
        WL = W @ L
        lin.weight.copy_((W - alpha * WL @ Q.T).to(lin.weight.dtype))
        lin.bias.copy_((b + alpha * WL @ (Q.T @ mu)).to(lin.bias.dtype))
        proc = AutoProcessor.from_pretrained(adapter.model_id)
    elif model in ("internvl3", "qwen3vl", "qwen25vl_slim"):  # slim export: the last linear of the projector / main merger produces
        # the LM-read tokens (as Qwen2.5-VL). Qwen3-VL: the main merger only; its DeepStack mergers are not erased
        from agnosia.models.slim import base_dir, read, weight_map, write_slim

        src = base_dir(adapter.model_id)
        lin = {"internvl3": "multi_modal_projector.linear_2", "qwen3vl": "model.visual.merger.linear_fc2",
               "qwen25vl_slim": "visual.merger.mlp.2"}[model]
        keys = [f"{lin}.weight", f"{lin}.bias"]
        cur = read(src, weight_map(src), keys)
        W, b = cur[keys[0]].double(), cur[keys[1]].double()
        P = alpha * L @ Q.T
        write_slim(adapter.model_id, {keys[0]: (W - P @ W).to(cur[keys[0]].dtype),
                                      keys[1]: (b - P @ b + P @ mu).to(cur[keys[1]].dtype)}, out)
        print(f"exported {model} with {s['kind']} eraser (alpha={alpha}) -> {out} (slim)")
        return
    else:
        raise ValueError(model)
    Path(out).mkdir(parents=True, exist_ok=True)
    m.save_pretrained(out, safe_serialization=True)
    proc.save_pretrained(out)
    print(f"exported {model} with {s['kind']} eraser (alpha={alpha}) -> {out}")


if __name__ == "__main__":
    args = dict(a.split("=", 1) for a in sys.argv[2:])
    if sys.argv[1] == "fit":
        fit(args["model"], args["kind"], args["out"], args.get("model_id"))
    else:
        export(args["model"], args["sub"], float(args["alpha"]), args["out"], args.get("model_id"))
