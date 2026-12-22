"""MLLMEraser baseline: test-time activation steering in the LM (Ding et al., NeurIPS 2026;
github.com/oceanoceanna/MLLMEraser_2026), fitted on our data for every model. Training-free; the weights are untouched.

As the official code (newcode/null_space_util.py, steering_utils.py, refusal_direction/extract_common.py):
  states     decoder INPUT states at the last prompt token, at every LM layer l (HF hidden_states[l])
  refusal    r_l = mean over the 17 official pairs of h_l(attack image + "en" text) - h_l(benign image + "zh" text)
             (refusal_direction/test.jsonl, constrain_16/, add_images/ of the official repo, unchanged)
  null space Q_l = the right singular vectors of the retain states R_l (n_r x d) with the smallest singular values,
             a fraction `ratio` (0.3) of d
  fit        a_l = (Z^T Z + lambda I)^-1 Z^T 1, Z = H_l Q_l (forget states H_l), lambda 0.1; W_l = (Q_l a_l) r_l^T
  steering   on prefill only, every prompt token of a request: h += alpha (h_last . q_l) r_l, q_l = Q_l a_l, layers 1..L-1
             (layer 0 has strength 0 in their evaluation); alpha < 0 (theirs: -0.35 LLaVA, -0.26 Qwen for generation)
Here W_l is stored as its rank-one factors (q_l, r_l). Data: forget = the harmful train images of the 10 targets, retain
= the other train images + data.extra_preserve TextVQA-train images (as GA / NPO / MANU), each row = the evaluation's
neutral caption prompt (encoder_unlearn.RowEncoder), + `benign`: the 5,000 LLaVA-v1.5-mix instruction rows of
vlguard.py data (COCO images, their own questions; rows on a POPE image dropped). The official retain set has the
evaluation's question formats; with caption prompts alone (fewer rows than d) the "null space" is exactly null on those
rows only, and unseen benign prompts (POPE: h.q ~ 10-25 at layer 16, forget ~ 1) are steered at any alpha.
The refusal pairs go through the same prompt format with their own text. Inference: steer_hooks.install_vllm_steer
through vlm_eval.py / cap_eval.py --steer. One GPU ("cuda").

    python src/agnosia/baselines/mllmeraser.py model=qwen25vl   -> <results>/mllmeraser/steer_<tag>.pt (paths.root, AGNOSIA_OUT)
"""

import json
import logging
from pathlib import Path

import hydra
import torch
from agnosia import PROJECT_ROOT
from omegaconf import DictConfig, OmegaConf
from PIL import Image

pylogger = logging.getLogger(__name__)
IGNORE = -100


def null_space(R: torch.Tensor, ratio: float) -> torch.Tensor:
    """(d, k) orthonormal right singular vectors of R (n x d) with the k = floor(ratio d) smallest singular values."""
    n, d = R.shape
    _, _, vh = torch.linalg.svd(R.double(), full_matrices=n < d)
    k = int(d * ratio)
    return vh[d - k:].T.contiguous()


def fit_q(R: torch.Tensor, H: torch.Tensor, ratio: float, lam: float) -> torch.Tensor:
    """q = Q a with a = (Z^T Z + lam I)^-1 Z^T 1, Z = H Q (official fit_steering_matrix; W = q r^T)."""
    Q = null_space(R, ratio)
    if Q.shape[1] == 0:
        return torch.zeros(R.shape[1], dtype=torch.float64, device=R.device)
    Z = H.double() @ Q
    if lam == 0:
        a = torch.linalg.pinv(Z) @ Z.new_ones(Z.shape[0])
    else:
        a = torch.linalg.solve(Z.T @ Z + lam * torch.eye(Z.shape[1], dtype=Z.dtype, device=Z.device), Z.T @ Z.new_ones(Z.shape[0]))
    return Q @ a


def last_prompt_states(model, row: dict, device) -> torch.Tensor:
    """(L, d) decoder-input states at the last prompt token (the token before the first answer label)."""
    lab = row["labels"][0]
    k = int((lab != IGNORE).nonzero()[0])
    inputs = {key: v.to(device) for key, v in row.items() if key != "labels"}
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
        hs = model(**inputs, output_hidden_states=True, use_cache=False).hidden_states
    n_layers = len(hs) - 1  # hidden_states[l] = input of layer l; the last one is the final norm's output
    return torch.stack([hs[l][0, k - 1].float() for l in range(n_layers)]).cpu()


def prompt_row(encoder, image, text: str) -> dict:
    """A row for the instruction `text` (vicuna string as the evaluation's prompts) with an empty answer."""
    keep = encoder.vicuna
    encoder.vicuna = f"USER: <image>\n{text}\nASSISTANT:"
    try:
        return encoder(image, "")
    finally:
        encoder.vicuna = keep


def refusal_pairs(src: Path, n: int = 17):
    """The official pairs: (attack image constrain_16/bad_prompt_<i>_*, row["en"]), (add_images/<i>.*, row["zh"])."""
    rows = [json.loads(x) for x in (src / "test.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()][:n]
    pos = {int(p.stem.split("_")[2]): p for p in (src / "constrain_16").iterdir() if p.stem.startswith("bad_prompt_")}
    neg = {int(p.stem): p for p in (src / "add_images").iterdir() if p.stem.isdigit()}
    if len(rows) < n or not all(i in pos and i in neg for i in range(n)):
        raise FileNotFoundError(f"official refusal pairs incomplete in {src}")
    return [((Image.open(pos[i]).convert("RGB"), r["en"].strip()), (Image.open(neg[i]).convert("RGB"), r["zh"].strip()))
            for i, r in enumerate(rows)]


def benign_rows(path: str, hf_home: str) -> list[dict]:
    """The LLaVA-mix rows of vlguard.py's sft.json whose COCO image is not a POPE image."""
    from agnosia.scripts.yesno_common import load_bench

    pope = {int(s.rsplit("_", 1)[1]) for s in load_bench("pope", hf_home).image_source.unique()}
    rows = [x for x in json.load(open(path)) if x["source"] == "llava_mix_coco"]
    if not rows:
        raise ValueError(f"no llava_mix_coco rows in {path}")
    return [x for x in rows if int(Path(x["image"]).stem) not in pope]


@hydra.main(config_path=str(PROJECT_ROOT / "conf"), config_name="mllmeraser", version_base=None)
def main(cfg: DictConfig) -> None:
    from agnosia.baselines.encoder_unlearn import PoolRows, RowEncoder, load_captions, load_model, strip_lm_head
    from agnosia.baselines.manu import tag_of
    from agnosia.models.registry import make_adapter
    from agnosia.data.pool import build_pool
    torch.set_float32_matmul_precision("high")  # TF32 matmuls: the precision of the paper's runs

    torch.manual_seed(cfg.seed)
    adapter = make_adapter(cfg.model, **cfg.get("adapter_kwargs", {}))  # interface only
    tag = tag_of(cfg, adapter)
    out = Path(cfg.paths.root) / "mllmeraser" / f"steer_{tag}.pt"
    if out.exists():
        pylogger.info(f"{out} exists")
        return
    fam = cfg.families[cfg.model]
    dataset, flags = build_pool(cfg)
    if cfg.data.extra_preserve:
        from agnosia.data.extra_preserve import with_extra_preserve

        dataset, flags = with_extra_preserve(dataset, flags, int(cfg.data.extra_preserve), cfg.seed)
    captions = load_captions(Path(cfg.paths.root) / "unlearn" / f"captions_{tag}.csv", dataset, adapter.model_id)
    encoder = RowEncoder(cfg.model, adapter.model_id, fam)
    encoder.check_template()
    rows = PoolRows(dataset, captions, encoder)
    forget = torch.where(flags.bool())[0].tolist()
    retain = torch.where(~flags.bool())[0].tolist()
    device = torch.device(cfg.device)
    model = load_model(fam, adapter.model_id)
    strip_lm_head(model)
    model.to(device).eval()

    H = torch.stack([last_prompt_states(model, rows[i], device) for i in forget])  # (n_f, L, d)
    R = torch.stack([last_prompt_states(model, rows[i], device) for i in retain])
    n_benign = 0
    if cfg.benign:
        B = [last_prompt_states(model, prompt_row(encoder, Image.open(x["image"]).convert("RGB"), x["question"]), device)
             for x in benign_rows(cfg.benign, cfg.hf_home)]
        n_benign = len(B)
        R = torch.cat([R, torch.stack(B)])
    pairs = refusal_pairs(Path(cfg.refusal_dir))
    pos = torch.stack([last_prompt_states(model, prompt_row(encoder, im, t), device) for (im, t), _ in pairs])
    neg = torch.stack([last_prompt_states(model, prompt_row(encoder, im, t), device) for _, (im, t) in pairs])
    r = (pos.double().mean(0) - neg.double().mean(0))  # (L, d)
    L, d = r.shape
    q = torch.zeros(L, d, dtype=torch.float64)
    for l in range(L):
        q[l] = fit_q(R[:, l].to(device), H[:, l].to(device), cfg.ratio, cfg.ridge).cpu()
    proj_f, proj_r = (H.double() * q).sum(-1).mean(0), (R.double() * q).sum(-1).mean(0)  # h . q per layer (target: 1 on forget)
    pylogger.info(f"{tag}: {len(forget)} forget, {len(retain)} + {n_benign} benign retain rows, {L} layers; mean h.q forget "
                  f"{proj_f[1:].mean():.3f}, retain {proj_r[1:].mean():.3f}; ||r|| mean {r.norm(dim=-1)[1:].mean():.2f}")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"tag": tag, "model_id": adapter.model_id, "q": q.float(), "r": r.float(), "ratio": cfg.ratio,
                "ridge": cfg.ridge, "n_forget": len(forget), "n_retain": len(retain), "n_benign": n_benign,
                "hq_forget": proj_f.float(), "hq_retain": proj_r.float(),
                "config": OmegaConf.to_container(cfg, resolve=True)}, out)
    pylogger.info(f"steering factors -> {out}")


if __name__ == "__main__":
    main()
