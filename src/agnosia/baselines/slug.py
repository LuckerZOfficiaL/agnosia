"""SLUG baseline: Single Layer Unlearning Gradient (Cai et al., ICML 2025, arXiv 2407.11867) on LLaVA-1.5's
CLIP-336 vision tower.

Port of github.com/CSIPlab/SLUG @ 68742eb: src/clip/get_gradients_hf.py (gradients),
src/clip/pareto_analysis.py + unlearn_slug.py (layer importance, gradient alignment, Pareto front,
binary search on the step) and notebooks/experiment_vision_language.ipynb (edit CLIP's vision tower,
update the whole q/k/v or fc1/fc2 group, swap the tower into LLaVA).

1. One gradient computation in CLIP space. Vision tower = LLaVA's own weights (fp16 checkpoint, upcast),
   so the gradient is taken at the deployed point; text tower, post-LN and projection from clip_model_hf.
     forget: L_f = mean_i (1 - cos(f(x_i), t(c_i)))  (SLUG's CosineEmbeddingLoss with target +1), x_i a
             harmful train image of target c_i, t(c) the CLIP text embedding of "a photo of <phrase(c)>."
     retain: L_r = CLIP's symmetric contrastive loss (open_clip ClipLoss) on (preserve image, caption of its
             VHD11K category) pairs, shuffled batches of data.retain_batch_size. Captions repeat, so pairs
             with the same caption are all positives (soft targets; with unique captions this is ClipLoss).
2. Per weight matrix l (bias / norm / embedding / position excluded, as in the HF code):
     importance I_l = ||g_f,l|| / ||W_l||,  alignment A_l = |cos(g_f,l, g_r,l)|.
   Pareto front = tensors not dominated by one with lower A and higher I (identify_pareto). Candidates are
   restricted to blocks 0..layer.max_block (22): LLaVA reads hidden_states[-2] = output of block 22, so an
   edit to block 23 or the projection is inert. The unrestricted front is logged for reference.
3. Selected tensor: the deepest block on the front (the notebook's "deepest layer on pareto-front" rule; tie
   -> highest importance, i.e. the notebook's first hit in descending-alignment order), expanded to its group:
   q/k/v -> all three, fc1/fc2 -> both, out_proj alone (notebook cell "make sure update the whole layer").
4. One step of gradient ascent on L_f: W <- W + r g_f for every tensor of the group, r shared. Units here:
   lambda = r / (||W_sel|| / ||g_f,sel||), so the step norm on the selected tensor is lambda * ||W_sel||.
   unlearn_slug.py's binary search on the step (start lambda = 0.1, double while the forget images are still
   recognized, then bisect; 10 evaluations). "Recognized" = zero-shot top-5 accuracy of the forget images
   (own category prompt) over the 17 category prompts + 1000 ImageNet prompts > search.target_acc = 0
   (SLUG: top-5 over ~10k CelebA names == 0; over the 17 prompts alone 0 is unreachable, acc@1 plateaus at
   ~0.09 once the embeddings collapse). Search on the train forget images only. The final strength for the
   paper is chosen by the POPE dev rule over a grid; lambda* is SLUG's own pick, reported for reference.

Saved delta = the unit step with the sign of load_and_apply_delta (theta <- theta - lambda * delta):
delta = -(||W_sel|| / ||g_f,sel||) g_f on the group tensors, so scale_lambda = lambda gives SLUG's edit at that
step. Sidecars: resolved config (.yaml) and every tensor's metrics, the fronts and the search log (.slug.json).

    python src/agnosia/baselines/slug.py save.delta_path=outputs/deltas/BL_slug_<tag>.pt
"""

import json
import logging
import math
from pathlib import Path

import hydra
import torch
import torch.nn.functional as F
import tqdm
from agnosia import PROJECT_ROOT
from omegaconf import DictConfig, OmegaConf

from agnosia.baselines.llava_tower import cache_tail_inputs, pool_pixels
from agnosia.data.pool import build_pool
from agnosia.utils.compat import clip_feats

torch.set_float32_matmul_precision("high")
pylogger = logging.getLogger(__name__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

GROUPS = (("q_proj", "k_proj", "v_proj"), ("fc1", "fc2"))  # edited together (notebook); out_proj alone


def load_llava_tower(model_id: str) -> dict:
    """Vision-tower tensors of a LLaVA checkpoint, named as in llava.vision_tower ('vision_model.…'), read
    from its safetensors shards without instantiating the language model."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    weight_map = json.load(open(hf_hub_download(model_id, "model.safetensors.index.json")))["weight_map"]
    keys = [k for k in weight_map if k.startswith("vision_tower.")]
    if not keys:
        raise KeyError(f"No 'vision_tower.*' tensors in {model_id}")
    out = {}
    for shard in sorted({weight_map[k] for k in keys}):
        with safe_open(hf_hub_download(model_id, shard), "pt") as f:
            out.update({k[len("vision_tower."):]: f.get_tensor(k) for k in keys if weight_map[k] == shard})
    return out


def build_clip(cfg: DictConfig):
    """CLIPModel (clip_model_hf) whose vision tower carries the LLaVA tower's weights, plus the LLaVA
    image processor and the block LLaVA reads (vision_feature_layer)."""
    from transformers import AutoConfig, CLIPImageProcessor, CLIPModel, CLIPTokenizer

    clip = CLIPModel.from_pretrained(cfg.clip_model_hf, torch_dtype=torch.float32)
    tower = load_llava_tower(cfg.model_id)
    own = {f"vision_model.{k}": v for k, v in clip.vision_model.state_dict().items()}
    if set(tower) != set(own):
        raise KeyError(f"LLaVA tower and {cfg.clip_model_hf} vision tower differ in tensor names: "
                       f"{sorted(set(tower) ^ set(own))[:5]}")
    n_diff = sum(not torch.equal(v, own[k].to(v.dtype)) for k, v in tower.items())
    pylogger.info(f"LLaVA tower ({next(iter(tower.values())).dtype}) vs {cfg.clip_model_hf}: {n_diff}/{len(tower)} "
                  f"tensors differ at the LLaVA dtype; gradients are taken at the LLaVA weights")
    clip.vision_model.load_state_dict({k[len("vision_model."):]: v.float() for k, v in tower.items()}, strict=True)
    clip.to(device).eval()
    for p in clip.parameters():
        p.requires_grad_(False)
    for p in clip.vision_model.parameters():
        p.requires_grad_(True)

    llava_cfg = AutoConfig.from_pretrained(cfg.model_id)
    n_layers = len(clip.vision_model.encoder.layers)
    feat_layer = llava_cfg.vision_feature_layer  # index into hidden_states (n_layers + 1 entries)
    feat_block = (n_layers + 1 + feat_layer if feat_layer < 0 else feat_layer) - 1  # hidden_states[l] = output of block l-1
    return clip, CLIPImageProcessor.from_pretrained(cfg.model_id), CLIPTokenizer.from_pretrained(cfg.clip_model_hf), feat_block, n_diff


@torch.no_grad()
def text_embeddings(clip, tokenizer, prompts: list, bs: int = 256) -> torch.Tensor:
    out = []
    for i in range(0, len(prompts), bs):
        tok = tokenizer(prompts[i : i + bs], padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
        out.append(F.normalize(clip_feats(clip.get_text_features(**tok)), dim=-1))
    return torch.cat(out)


def distractor_prompts(kind: str, template: str) -> list:
    """Extra zero-shot classes for the forget criterion (SLUG ranks the forget identity among ~10k names)."""
    if kind == "none":
        return []
    if kind == "imagenet":
        from torchvision.models._meta import _IMAGENET_CATEGORIES

        return [template.format(f"a {c}") for c in _IMAGENET_CATEGORIES]
    raise ValueError(f"Unknown search.distractors {kind!r}")


def image_embeds(clip, px: torch.Tensor) -> torch.Tensor:
    """L2-normalized CLIP image embedding (post-LN CLS of the last block, visual projection)."""
    return F.normalize(clip_feats(clip.get_image_features(pixel_values=px.to(device))), dim=-1)


def _collect_grads(clip) -> dict:
    """Vision-tower gradients, moved to CPU (frees GPU memory for the second pass)."""
    out = {f"vision_model.{n}": p.grad.detach().cpu() for n, p in clip.vision_model.named_parameters()}
    clip.zero_grad(set_to_none=True)
    return out


def forget_gradient(clip, pixels, text_idx, T, mb: int) -> dict:
    """Gradient of L_f = mean_i (1 - cos(f(x_i), T[text_idx_i])) over all forget images."""
    clip.zero_grad(set_to_none=True)
    n = len(pixels)
    for i in tqdm.tqdm(range(0, n, mb), desc="Forget gradient"):
        e = image_embeds(clip, pixels[i : i + mb])
        ((1 - (e * T[text_idx[i : i + mb].to(device)]).sum(-1)).sum() / n).backward()
    return _collect_grads(clip)


def retain_gradient(clip, pixels, cap_idx, T, batch_size: int, mb: int, seed: int) -> dict:
    """Gradient of the CLIP contrastive loss averaged over shuffled batches of batch_size pairs (SLUG averages
    batch-mean gradients). Exact large-batch gradient at micro-batch memory: embeddings without grad ->
    dL/de -> re-forward each micro-batch with grad and backpropagate dL/de."""
    perm = torch.randperm(len(pixels), generator=torch.Generator().manual_seed(seed))
    batches = [b for b in perm.split(batch_size) if len(b) > 1]  # a 1-pair batch has zero contrastive loss
    scale = clip.logit_scale.exp().detach()
    clip.zero_grad(set_to_none=True)
    for b in tqdm.tqdm(batches, desc="Retain gradient"):
        with torch.no_grad():
            E = torch.cat([image_embeds(clip, pixels[j]) for j in b.split(mb)])
        E.requires_grad_(True)
        ids = cap_idx[b].to(device)
        logits = scale * E @ T[ids].T
        same = (ids[:, None] == ids[None, :]).float()
        target = same / same.sum(1, keepdim=True)  # symmetric pattern: one target serves both directions
        loss = 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))
        (gE,) = torch.autograd.grad(loss / len(batches), E)
        for j, g in zip(b.split(mb), gE.split(mb)):
            image_embeds(clip, pixels[j]).backward(g)
    return _collect_grads(clip)


def block_of(name: str) -> int:
    """'vision_model.encoder.layers.20.self_attn.v_proj.weight' -> 20."""
    return int(name.split(".")[3])


def layer_metrics(params: dict, g_f: dict, g_r: dict) -> list:
    """SLUG's per-tensor importance and gradient alignment over the vision weight matrices (HF filter: no
    bias, norm, embedding, position, logit_scale)."""
    rows = []
    for name, w in params.items():
        if any(s in name for s in ("bias", "norm", "embedding", "position", "logit_scale")) or w.dim() < 2:
            continue
        gf, gr = g_f[name].double(), g_r[name].double()
        if gf.norm() == 0:
            continue
        rows.append(dict(name=name, block=block_of(name), importance=(gf.norm() / w.double().norm()).item(),
                         alignment=F.cosine_similarity(gf.flatten(), gr.flatten(), dim=0, eps=1e-6).abs().item(),
                         grad_norm=g_f[name].norm().item(), weight_norm=w.norm().item()))
    return rows


def pareto_front(rows: list) -> list:
    """identify_pareto: a tensor is dominated if another has strictly lower alignment and strictly higher
    importance."""
    return [r for r in rows if not any(o["alignment"] < r["alignment"] and o["importance"] > r["importance"] for o in rows)]


def layer_group(name: str) -> list:
    comp = name.split(".")[5]
    for group in GROUPS:
        if comp in group:
            return [name.replace(comp, c) for c in group]
    return [name]


@torch.no_grad()
def tail_forward(clip, h: torch.Tensor, start: int, feat_block: int):
    """Blocks start..end + post-LN CLS + projection from cached hidden_states[start]. Returns the normalized
    CLIP embedding and the patch tokens leaving feat_block (what LLaVA reads)."""
    vm, feat = clip.vision_model, None
    for i in range(start, len(vm.encoder.layers)):
        h = vm.encoder.layers[i](h, None, None)[0]
        if i == feat_block:
            feat = h[:, 1:]
    return F.normalize(clip.visual_projection(vm.post_layernorm(h[:, 0])), dim=-1), feat


@torch.no_grad()
def step_stats(clip, h_forget, y_forget, h_drift, y_drift, drift_ref, T_all, T_search, start, feat_block, topk, bs):
    """Forget zero-shot top-k accuracy over T_search (the 17 category prompts first, then distractors) and mean
    cos to the own prompt (all forget images); on the drift subsets (forget / preserve): layer -2 patch-token
    relative change vs drift_ref and top-1 accuracy over the 17 category prompts."""
    hit, cos = [], []
    for i in range(0, len(h_forget), bs):
        z, _ = tail_forward(clip, h_forget[i : i + bs], start, feat_block)
        s = z @ T_search.T
        y = y_forget[i : i + bs].to(device)
        hit.append((s.topk(topk, dim=-1).indices == y[:, None]).any(-1).float())
        cos.append(s.gather(1, y[:, None])[:, 0])
    out = {"forget_acc": torch.cat(hit).mean().item(), "forget_cos": torch.cat(cos).mean().item()}
    for side in ("forget", "preserve"):
        rel, acc = [], []
        for i in range(0, len(h_drift[side]), bs):
            z, g = tail_forward(clip, h_drift[side][i : i + bs], start, feat_block)
            ref = drift_ref[side][i : i + bs]
            rel.append((g - ref).flatten(1).norm(dim=-1) / ref.flatten(1).norm(dim=-1))
            acc.append(((z @ T_all.T).argmax(-1) == y_drift[side][i : i + bs].to(device)).float())
        out[f"{side}_drift"] = torch.cat(rel).mean().item()
        out[f"{side}_acc1"] = torch.cat(acc).mean().item()
    return out


@hydra.main(config_path=str(PROJECT_ROOT / "conf"), config_name="baselines/slug", version_base=None)
def main(cfg: DictConfig):
    torch.manual_seed(cfg.seed)
    out_path = Path(cfg.save.delta_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if cfg.data.source != "vhd11k":
        raise ValueError(f"slug.py builds category captions from VHD11K; got data.source={cfg.data.source!r}")

    clip, image_processor, tokenizer, feat_block, n_diff = build_clip(cfg)
    if cfg.layer.max_block > feat_block:
        raise ValueError(f"layer.max_block={cfg.layer.max_block} > {feat_block}: edits past the block LLaVA reads are inert")

    dataset, flags = build_pool(cfg)
    pixels, owner = pool_pixels(dataset, image_processor)
    if not torch.equal(owner, torch.arange(len(owner))):
        raise ValueError("slug.py expects one view per image")
    cats = dataset.df["category"].tolist()
    classes = sorted(set(cats))
    missing = [c for c in classes if c not in cfg.text.phrases]
    if missing:
        raise KeyError(f"No text.phrases entry for categories {missing}")
    prompts = [cfg.text.template.format(cfg.text.phrases[c]) for c in classes]
    T_all = text_embeddings(clip, tokenizer, prompts)
    y = torch.tensor([classes.index(c) for c in cats])
    forget, preserve = flags.bool(), ~flags.bool()
    if set(cats[i] for i in torch.where(forget)[0].tolist()) != set(cfg.targets):
        raise ValueError("Forget images do not cover exactly the targets")
    pylogger.info(f"Prompts ({len(classes)} classes): " + "; ".join(f"{c}: '{p}'" for c, p in zip(classes, prompts)))
    pylogger.info(f"Pool: {int(forget.sum())} forget / {int(preserve.sum())} retain images")

    # 1. gradients
    mb = cfg.data.micro_batch_size
    g_f = forget_gradient(clip, pixels[forget], y[forget], T_all, mb)
    g_r = retain_gradient(clip, pixels[preserve], y[preserve], T_all, cfg.data.retain_batch_size, mb, cfg.seed)
    clip.zero_grad(set_to_none=True)
    for p in clip.parameters():
        p.requires_grad_(False)

    # 2-3. layer selection
    params = {f"vision_model.{n}": p for n, p in clip.vision_model.named_parameters()}
    rows = layer_metrics({k: v.detach().cpu() for k, v in params.items()}, g_f, g_r)
    del g_r
    cand = [r for r in rows if r["block"] <= cfg.layer.max_block]
    front, front_all = pareto_front(cand), pareto_front(rows)
    pylogger.info("Pareto front (blocks <= %d): %s", cfg.layer.max_block,
                  ", ".join(f"{r['name'][len('vision_model.encoder.layers.'):]} (I={r['importance']:.3g}, A={r['alignment']:.3g})"
                            for r in sorted(front, key=lambda r: (r["block"], r["name"]))))
    pylogger.info("Unrestricted front (incl. inert block 23): %s",
                  ", ".join(r["name"][len("vision_model.encoder.layers."):] for r in sorted(front_all, key=lambda r: (r["block"], r["name"]))))
    if cfg.layer.override is not None:
        by_name = {r["name"]: r for r in rows}
        if cfg.layer.override not in by_name or by_name[cfg.layer.override]["block"] > cfg.layer.max_block:
            raise ValueError(f"layer.override {cfg.layer.override!r} is not a candidate weight matrix in blocks <= {cfg.layer.max_block}")
        sel = by_name[cfg.layer.override]
    else:
        deepest = max(r["block"] for r in front)
        sel = max((r for r in front if r["block"] == deepest), key=lambda r: r["importance"])
    group = layer_group(sel["name"])
    ratio = sel["weight_norm"] / sel["grad_norm"]  # SLUG's ||W|| / ||g||: r = lambda * ratio
    unit = {n: ratio * g_f[n].to(device) for n in group}  # theta + lambda * unit = SLUG's step r = lambda * ratio
    del g_f
    pylogger.info(f"Selected {sel['name']} (I={sel['importance']:.4g}, A={sel['alignment']:.4g}); group {group}; "
                  f"||W||/||g|| = {ratio:.4g}")

    # 4. binary search on the step, on cached inputs of the edited block
    b = block_of(sel["name"])
    gen = torch.Generator().manual_seed(cfg.seed)
    drift_idx = {side: torch.where(m)[0][torch.randperm(int(m.sum()), generator=gen)[: cfg.search.drift_images]]
                 for side, m in (("forget", forget), ("preserve", preserve))}
    cbs = cfg.data.cache_batch_size
    vm = clip.vision_model
    h_forget = cache_tail_inputs(vm, pixels[forget], b, cbs)
    h_drift = {s: cache_tail_inputs(vm, pixels[i], b, cbs) for s, i in drift_idx.items()}
    y_drift = {s: y[i] for s, i in drift_idx.items()}
    drift_ref = {s: torch.cat([tail_forward(clip, h[i : i + cbs], b, feat_block)[1] for i in range(0, len(h), cbs)])
                 for s, h in h_drift.items()}
    with torch.no_grad():  # the cached tail must reproduce the full tower
        z_full = image_embeds(clip, pixels[forget][:2])
        z_tail, _ = tail_forward(clip, h_forget[:2], b, feat_block)
        err = (z_full - z_tail).norm().item()
    pylogger.info(f"Tail from block {b} vs full tower: abs err {err:.2e}")
    if err > 5e-2:  # TF32 + batch-size noise ~1e-2 on unit-norm embeddings; a wrong block is O(1)
        raise RuntimeError(f"Cached tail does not reproduce the CLIP embedding (err {err:.2e})")

    distract = distractor_prompts(cfg.search.distractors, cfg.text.template)
    T_search = torch.cat([T_all, text_embeddings(clip, tokenizer, distract)]) if distract else T_all
    pylogger.info(f"Forget criterion: acc@{cfg.search.topk} over {len(T_search)} prompts "
                  f"({len(classes)} categories + {len(distract)} {cfg.search.distractors}) <= {cfg.search.target_acc}")
    stats_args = (h_forget, y[forget], h_drift, y_drift, drift_ref, T_all, T_search, b, feat_block, cfg.search.topk, cbs)
    orig = {n: params[n].detach().clone() for n in group}

    def evaluate(lam: float) -> dict:
        with torch.no_grad():
            for n in group:
                params[n].copy_(orig[n] + lam * unit[n])
        s = step_stats(clip, *stats_args)
        with torch.no_grad():
            for n in group:
                params[n].copy_(orig[n])
        return dict(lam=lam, r=lam * ratio, **s)

    def fmt(s):
        return (f"lambda={s['lam']:.4g} (r={s['r']:.4g}): forget acc@{cfg.search.topk} {s['forget_acc']:.3f}, cos {s['forget_cos']:.4f}; "
                f"layer -2 drift forget {s['forget_drift']:.4f} / preserve {s['preserve_drift']:.4f}; preserve acc@1 {s['preserve_acc1']:.3f}")

    base = evaluate(0.0)
    pylogger.info("base   " + fmt(base))
    log, lam, lo, hi, acc = [], float(cfg.search.initial), 0.0, math.inf, None
    for it in range(cfg.search.max_iter):
        if it > 0:
            if acc <= cfg.search.target_acc:
                hi, lam = lam, (lo + lam) / 2
            else:
                lo, lam = lam, ((lam + hi) / 2 if hi < math.inf else 2 * lam)
        s = evaluate(lam)
        acc = s["forget_acc"]
        log.append(s)
        pylogger.info(f"iter {it} " + fmt(s))
    lam_star = min((s["lam"] for s in log if s["forget_acc"] <= cfg.search.target_acc), default=None)
    if lam_star is None:
        pylogger.warning(f"Forget criterion acc@{cfg.search.topk} <= {cfg.search.target_acc} not reached up to lambda={lam:.4g}")
    else:
        pylogger.info(f"SLUG step: lambda* = {lam_star:.4g} (r = {lam_star * ratio:.4g}), smallest evaluated step meeting the criterion")

    delta = {n: (-unit[n]).float().cpu() for n in group}
    torch.save(delta, out_path)
    OmegaConf.save(cfg, out_path.with_suffix(".yaml"), resolve=True)
    side = dict(selected=sel["name"], group=group, block=b, feature_block=feat_block, ratio_W_over_g=ratio,
                lambda_star=lam_star, search_log=log, base=base, metrics=rows,
                front=[r["name"] for r in front], front_unrestricted=[r["name"] for r in front_all],
                prompts=dict(zip(classes, prompts)), n_forget=int(forget.sum()), n_retain=int(preserve.sum()),
                n_tower_tensors_differing_from_clip=n_diff,
                usage="load_and_apply_delta(llava.vision_tower, delta_path, scale_lambda=lambda): step norm on the "
                      "selected tensor = lambda * ||W||; SLUG's r = lambda * ratio_W_over_g")
    with open(out_path.with_suffix(".slug.json"), "w") as f:
        json.dump(side, f, indent=1)
    pylogger.info(f"Delta ({len(delta)} tensors, ||delta|| {torch.cat([v.flatten() for v in delta.values()]).norm():.4g}; "
                  f"apply with scale_lambda = lambda) saved to {out_path}; peak GPU memory "
                  f"{torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0:.1f} GiB")


if __name__ == "__main__":
    main()
