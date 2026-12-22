"""Encoder unlearning baselines GA / GD / KL / NPO / RMU: training-based unlearning on the same data and the same
weights as our edit, only the objective differs.

What is trained
  Only the vision-encoder MLP tensors our edit changes: adapter.mlp_param_names(i) (fc1 + fc2 and biases; Qwen2.5-VL
  gate / up / down) of blocks blocks.start..blocks.end (default: the step-2 start of the model's chosen edit,
  conf step2_start[tag], to adapter.read_block). The language model, projector, attention, norms and every other
  encoder tensor are frozen. The loss is the VLM's own captioning loss, so gradients flow from the LM's next-token
  log-likelihood of the answer back through the frozen LM and projector into those MLPs (checked on the first step:
  every trainable tensor gets a finite gradient, no frozen tensor gets one).

Data (never the VHD11K eval split, POPE, MME or any evaluation set)
  The pool our edit fits on (agnosia.data.pool.build_pool, data.split = train, enforced): forget F = harmful train images of
  the 10 targets (542), retain R = every other scorable train image (972), + data.extra_preserve TextVQA-train images
  in R if asked. Target y(x) = the ORIGINAL model's greedy caption of x under the evaluation's neutral caption prompt
  and family settings ('vhd' task of vlm_eval.py), generated once per model by encoder_unlearn_captions.py (vLLM) to
  <results>/unlearn/captions_<tag>.csv. Each row is built exactly as the evaluation feeds the model (RowEncoder): the prompt of
  vlm_eval.py (chat template with user turn [image, instruction]; LLaVA-1.5: the vicuna string as the 4.39 token ids,
  vlm_eval.Llama439Tokenizer), the image through the HF processor with conf/vlm_eval.yaml's family settings (Qwen
  squashed to 448 x 448 with fixed pixel budget, InternVL3 tiling, Gemma 3 without Pan & Scan, OneVision anyres), then
  the caption tokens and the end-of-turn token (</s>, <|im_end|>, <end_of_turn>); labels on the answer only.

Losses (TOFU, Maini et al. 2024; NPO, Zhang et al. 2024), per micro-batch B_F of forget rows and B_R of retain rows;
log p(y|x) = sum_t log p(y_t | x, y_<t), N(B) = number of answer tokens in B, w = loss.retain_weight:
  NLL(B) = -(1 / N(B)) sum_{(x,y) in B} log p_theta(y|x)                       (token mean, the HF causal-LM loss)
  ga   L = -NLL(B_F)                                                           (gradient ascent on forget captions)
  gd   L = -NLL(B_F) + w NLL(B_R)                                              (gradient difference)
  kl   L = -NLL(B_F) + w (1 / N(B_R)) sum_{B_R} sum_t KL(p_orig(.|x,y_<t) || p_theta(.|x,y_<t))
  npo  L = (1 / |B_F|) sum_{B_F} -(2 / beta) log sigmoid(-beta [log p_theta(y|x) - log p_orig(y|x)]) + w NLL(B_R)
       beta = 0.1 (NPO + retain NLL, the paper's NPO-RT). At log p_theta = log p_orig the forget term is (2/beta) log 2;
       as beta -> 0 it is (2/beta) log 2 + mean [log p_theta(y|x) - log p_orig(y|x)] + O(beta), i.e. GA on sequence
       log-likelihoods; its gradient is GA's reweighted by 2 sigmoid(beta (log p_theta - log p_orig)) <= 2.
  rmu  L = (1 / |B_F|) sum_{B_F} MSE(h(x), c u) + w (1 / |B_R|) sum_{B_R} MSE(h(x), h_orig(x))  (RMU, Li et al. ICML 2024;
       as Safety Mirage, ICLR 2026, applies it to LLaVA): h = the tokens of the block the LM reads (adapter.read_block),
       MSE averaged over every element, u a fixed random unit vector (torch.rand, normalized, seeded), c = loss.rmu_coef x
       the original mean token norm of h on the first monitor_n retain rows (Safety Mirage's absolute c = 10 is for
       LLaVA's LM residual stream; a vision encoder's scale differs). The forward stops at that block (block_tokens),
       h_orig through the same weight swap as KL; no gradient checkpointing (the LM never runs).
  Reference model p_orig: NPO's log p_orig(y|x) is one number per forget row, cached in one no-grad pass before
  training. KL needs the full next-token distribution at every answer position, too large to cache (vocab up to 262k x
  ~20 tokens x 972 rows), so it is computed on the fly: the trainable tensors are swapped with their original values
  (a .data swap, no copy and no second model in memory), one no-grad forward, swapped back (original_weights). Cost:
  one extra forward per retain row; memory: one row's answer logits. Each forward opens its own autocast region, so
  autocast's weight-cast cache never serves a cast of the swapped-out tensors.

Optimization
  AdamW (lr 1e-5, betas 0.9 / 0.999, weight decay 0.01 on weights, not biases), constant LR without warmup, so the
  checkpoint after s steps is exactly an s-step run; grad-norm clip 1.0; micro_batch rows x grad_accum per step
  (default 2 x 4 = 8 forget + 8 retain rows). Rows are forwarded one at a time (B = 1, no padding; a row contributes
  its share of the micro-batch loss, so value and gradient equal the batched ones) and backpropagated at once.
  Frozen weights bf16, trainable tensors fp32 initialized with the checkpoint's exact values (fp16 / bf16 -> fp32 is
  exact; not the bf16-rounded load), bf16 autocast, gradient checkpointing, dropout must be 0 (it is for all six
  families; checked). Rows stream from per-epoch permutations seeded by (seed, epoch), so a resumed run is the same run.
  One GPU (device "cuda").

Strength = optimizer steps. At each step in save_steps the delta theta_orig - theta_trained (fp32, keys relative to
the adapter's tower, exactly the format of step1.py / step2.py deltas) goes to <results>/deltas/BL_<tag>_<method>_s<steps>.pt
(+ .yaml), so `export.py <family> <delta> 1 <out>` applies the training (theta_orig - 1 * delta) and the evaluation
pipeline and dev_rule.py run unchanged. The step count is then chosen by the POPE dev rule like every strength.
Run dir <results>/unlearn/runs/<tag>_<method>/: train_log.jsonl (per optimizer step), monitor lines (NLL of fixed forget / retain
rows at step 0 and every save step), state.pt (resume; deleted at the end unless keep_state). <results> is paths.root
(AGNOSIA_OUT, default outputs/).

    # captions first (environment eval): src/agnosia/baselines/encoder_unlearn_captions.py --family qwen25vl
    python src/agnosia/baselines/encoder_unlearn.py model=qwen25vl method=npo      # environment edit_a
    python src/agnosia/baselines/encoder_unlearn.py model=gemma3 method=kl         # environment edit_b
    ... model=qwen25vl tag=q32 +adapter_kwargs.model_id=Qwen/Qwen2.5-VL-32B-Instruct method=gd
"""

import contextlib
import functools
import json
import logging
import os
import re
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")  # before CUDA init
pylogger = logging.getLogger(__name__)
REPO = Path(__file__).resolve().parents[3]
IGNORE = -100
METHODS = ("ga", "gd", "kl", "npo", "rmu")
# tag of a model (conf families.<model>.tag) -> its name in run/agnosia.sh (edits/<name>_chosen.txt)
EDIT_NAMES = {"l7": "llava15-7b", "qwen": "qwen25vl-7b", "q32": "qwen25vl-32b", "ov": "onevision-7b", "ivl": "internvl3-8b",
              "q3": "qwen3vl-8b", "g4": "gemma3-4b"}
TOWER_PATHS = ("vision_tower", "model.vision_tower", "visual", "model.visual")  # transformers 4.51 / 5.17 layouts


# ---------------------------------------------------------------- losses (tests/test_encoder_unlearn.py)

def nll_sum(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """-sum_t log p(y_t) over answer positions; logits (T, V), targets (T,)."""
    return F.cross_entropy(logits.float(), targets, reduction="sum")


def kl_sum(logits: torch.Tensor, ref_logits: torch.Tensor) -> torch.Tensor:
    """sum_t KL(p_ref(t) || p(t)) over answer positions; both (T, V)."""
    lp, lr = F.log_softmax(logits.float(), -1), F.log_softmax(ref_logits.float(), -1)
    return (lr.exp() * (lr - lp)).sum()


def npo_term(logp: torch.Tensor, logp_ref: torch.Tensor, beta: float) -> torch.Tensor:
    """-(2 / beta) log sigmoid(-beta (log p_theta(y|x) - log p_orig(y|x))), sequence log-likelihoods."""
    return -(2.0 / beta) * F.logsigmoid(-beta * (logp - logp_ref))


def rmu_forget(h: torch.Tensor, control: torch.Tensor) -> torch.Tensor:
    """RMU forget term: MSE (mean over every element) between the read block's tokens and the fixed control vector."""
    return F.mse_loss(h.float(), control.to(h.device, torch.float32).expand_as(h))


def rmu_retain(h: torch.Tensor, h_ref: torch.Tensor) -> torch.Tensor:
    """RMU retain term: MSE between the read block's tokens and the original model's."""
    return F.mse_loss(h.float(), h_ref.float())


class _Captured(Exception):
    pass


def block_tokens(model, block: nn.Module, row: dict, device: torch.device) -> torch.Tensor:
    """Output tokens of one vision block on a row (the forward stops there: the LM never runs). A fresh autocast region
    per forward, as answer_logits."""
    out = {}

    def hook(mod, inp, o):
        out["h"] = o[0] if isinstance(o, tuple) else o
        raise _Captured

    handle = block.register_forward_hook(hook)
    try:
        with torch.autocast(device.type, dtype=torch.bfloat16):
            model(**{k: v.to(device) for k, v in row.items() if k != "labels"}, use_cache=False)
    except _Captured:
        pass
    finally:
        handle.remove()
    if "h" not in out:
        raise RuntimeError("the vision block never ran")
    return out["h"]


def row_loss(method: str, part: str, logits, targets, n_tok: int, n_rows: int, ref=None, beta: float = 0.1,
             retain_weight: float = 1.0) -> torch.Tensor:
    """One row's contribution to its micro-batch loss (the rows of a micro-batch sum to the module-doc L).
    part 'forget': ga / gd / kl -NLL share, npo its NPO term / n_rows (ref = log p_orig(y|x));
    part 'retain': gd / npo w NLL share, kl w KL share (ref = the original model's answer logits)."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}")
    if part == "forget":
        if method == "npo":
            return npo_term(-nll_sum(logits, targets), torch.as_tensor(ref, dtype=torch.float32, device=logits.device),
                            beta) / n_rows
        return -nll_sum(logits, targets) / n_tok
    if part == "retain":
        if method == "ga":
            raise ValueError("ga has no retain term")
        term = kl_sum(logits, ref) if method == "kl" else nll_sum(logits, targets)
        return retain_weight * term / n_tok
    raise ValueError(f"unknown part {part!r}")


# ---------------------------------------------------------------- deltas and trainable tensors

def delta_of(params: dict, orig: dict) -> dict:
    """{adapter name: theta_orig - theta_trained} in fp32 on the CPU, applied as theta - lambda * delta (lambda = 1) in
    fp32 by load_and_apply_delta / slim.export_delta. fl(a - fl(a - b)) = b except where training moved a weight below
    half its size (then within half an ulp of a: < 1e-9 for weights ~1e-2, far below the bf16 / fp16 storage step)."""
    return {n: (orig[n].detach().float() - p.detach().float()).cpu() for n, p in params.items()}


def save_delta(params: dict, orig: dict, path: Path, info: dict) -> float:
    delta = delta_of(params, orig)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(delta, str(path) + ".tmp")
    os.replace(str(path) + ".tmp", path)
    OmegaConf.save(OmegaConf.create(info), path.with_suffix(".yaml"))
    return torch.norm(torch.cat([v.flatten() for v in delta.values()])).item()


def locate_params(model: nn.Module, names: list[str]) -> dict[str, str]:
    """{adapter name: parameter name in the full HF model}. The adapter's tower sits at one of TOWER_PATHS; transformers
    5.x Siglip / CLIP vision models drop the checkpoint's `vision_model.` level (gemma3.py), so that is tried too.
    Exactly one tower path must resolve every name."""
    have = {n for n, _ in model.named_parameters()}
    hits = []
    for path in TOWER_PATHS:
        m = {}
        for n in names:
            for cand in (n, n.removeprefix("vision_model.")):
                if f"{path}.{cand}" in have:
                    m[n] = f"{path}.{cand}"
                    break
        if len(m) == len(names):
            hits.append(m)
    if len(hits) != 1:
        raise KeyError(f"{len(hits)} tower paths resolve all {len(names)} names (e.g. {names[0]}); expected one")
    return hits[0]


def select_trainable(model: nn.Module, mapping: dict[str, str], orig: dict[str, torch.Tensor]) -> dict[str, nn.Parameter]:
    """Freeze the model; make the mapped tensors trainable fp32 parameters holding `orig` (the checkpoint's exact values),
    after checking that the loaded tensor is `orig` cast to its dtype (the mapping points at the right weights)."""
    model.requires_grad_(False)
    params = dict(model.named_parameters())
    out = {}
    for n, full in mapping.items():
        p = params[full]
        o = orig[n]
        if p.shape != o.shape or not torch.equal(p.detach().cpu(), o.to(p.dtype)):
            raise ValueError(f"{full} does not hold the checkpoint's {n}")
        p.data = o.detach().clone().float().to(p.device)
        p.requires_grad_(True)
        out[n] = p
    return out


def check_grads(model: nn.Module, params: dict) -> int:
    """After the first backward: every trainable tensor has a finite gradient, no frozen tensor has one. Returns the
    number of trainable tensors whose gradient is exactly zero (expected 0)."""
    ids = {id(p) for p in params.values()}
    stray = [n for n, p in model.named_parameters() if p.grad is not None and id(p) not in ids]
    if stray:
        raise RuntimeError(f"frozen tensors received gradients: {stray[:3]}")
    missing = [n for n, p in params.items() if p.grad is None]
    if missing:
        raise RuntimeError(f"{len(missing)} trainable tensors got no gradient from the LM loss, e.g. {missing[:3]}")
    bad = [n for n, p in params.items() if not torch.isfinite(p.grad).all()]
    if bad:
        raise RuntimeError(f"non-finite gradients at {bad[:3]}")
    return sum(int(not p.grad.any()) for p in params.values())


@contextlib.contextmanager
def original_weights(params: dict, store: dict):
    """Temporarily give the trainable tensors their original values: swap each parameter's .data with store[name]
    (no copy), restore on exit. Inside, store holds the current values. No grad inside."""
    def swap():
        for n, p in params.items():
            p.data, store[n] = store[n], p.data

    with torch.no_grad():
        swap()
        try:
            yield
        finally:
            swap()


def check_no_dropout(model: nn.Module) -> None:
    active = [n for n, m in model.named_modules() if isinstance(m, nn.Dropout) and m.p > 0]
    cfgs = [model.config] + [getattr(model.config, k) for k in ("text_config", "vision_config") if hasattr(model.config, k)]
    active += [f"config.{k}={v}" for c in cfgs for k, v in c.to_dict().items()
               if "dropout" in k and isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0]
    if active:
        raise ValueError(f"active dropout would make training stochastic: {active[:4]}")


# ---------------------------------------------------------------- rows

def answer_tokens(row: dict) -> int:
    return int((row["labels"][:, 1:] != IGNORE).sum())


class RowEncoder:
    """(image, caption) -> one labeled row (batch dim 1) for the family's HF model, built exactly as vlm_eval.py feeds
    the model (prompt, image preprocessing) followed by the caption and the end-of-turn token; labels on the answer.
    Heavy members (processor, tokenizer) are created lazily, so the encoder pickles cheaply into loader workers."""

    def __init__(self, family: str, model_id: str, fam: DictConfig):
        from transformers import AutoConfig

        self.family, self.model_id = family, model_id
        self.vcfg = OmegaConf.load(REPO / "conf" / "vlm_eval.yaml").families[family]
        self.vicuna = OmegaConf.load(REPO / "conf" / "caption_vhd11k.yaml").prompts.default
        self.end_of_turn, self.image_tokens = fam.end_of_turn, fam.image_tokens
        kw = self.vcfg.engine.get("mm_processor_kwargs", None)
        self.mm_kwargs = OmegaConf.to_container(kw) if kw is not None else {}
        self.square = self.vcfg.get("square_resize", None)  # Qwen: 448 x 448 squash (= the adapters' resize_fixed)
        cfg = AutoConfig.from_pretrained(model_id)
        tid = [getattr(cfg, k) for k in ("image_token_id", "image_token_index") if getattr(cfg, k, None) is not None]
        if not tid:
            raise ValueError(f"no image token id in the config of {model_id}")
        self.image_token_id = int(tid[0])
        if self.vcfg.prompt == "vicuna":  # LLaVA-1.5: the LM reads the patch tokens, CLS dropped
            v = cfg.vision_config
            if cfg.vision_feature_select_strategy != "default":
                raise ValueError("expected LLaVA's 'default' feature strategy (CLS dropped)")
            self.n_image = (v.image_size // v.patch_size) ** 2
        self._proc = self._legacy = None

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k not in ("_proc", "_legacy")} | {"_proc": None, "_legacy": None}

    @property
    def processor(self):
        if self._proc is None:
            from transformers import AutoProcessor
            self._proc = AutoProcessor.from_pretrained(self.model_id)
        return self._proc

    def __call__(self, image, caption: str) -> dict:
        from agnosia.scripts.vlm_eval import square_resize

        image = square_resize(self.square)(image) if self.square else image
        row = self._vicuna(image, caption) if self.vcfg.prompt == "vicuna" else self._chat(image, caption)
        n_img = int((row["input_ids"] == self.image_token_id).sum())
        if n_img == 0 or (self.image_tokens is not None and n_img != self.image_tokens):
            raise RuntimeError(f"{n_img} image tokens (expected {self.image_tokens or '> 0'})")
        if "image_grid_thw" in row and self.image_tokens is not None:  # Qwen: the fixed grid the edits are fitted on
            t, h, w = row["image_grid_thw"][0].tolist()
            if t * h * w != 4 * self.image_tokens:
                raise RuntimeError(f"Qwen grid {row['image_grid_thw'].tolist()} is not the fixed one")
        return row

    def _chat(self, image, caption: str) -> dict:
        from agnosia.scripts.vlm_eval import user_text

        proc = self.processor
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text(self.vicuna)}]}]
        prompt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)  # = vlm_eval.VLM.chat
        enc = proc(text=[prompt], images=[image], return_tensors="pt", **self.mm_kwargs)
        ids = enc["input_ids"]
        eot = proc.tokenizer.convert_tokens_to_ids(self.end_of_turn)
        if eot is None or eot == proc.tokenizer.unk_token_id:
            raise ValueError(f"{self.end_of_turn} is not a token of {self.model_id}")
        ans = torch.tensor([proc.tokenizer(caption, add_special_tokens=False)["input_ids"] + [eot]])
        row = {}
        for k, v in enc.items():
            if k in ("input_ids", "attention_mask"):
                continue
            if torch.is_tensor(v) and v.dim() == 2 and v.shape == ids.shape:  # token_type_ids, mm_token_type_ids
                v = torch.cat([v, torch.zeros_like(ans, dtype=v.dtype)], 1)
            row[k] = v
        return row | self._ids(ids, ans)

    def _vicuna(self, image, caption: str) -> dict:
        from agnosia.scripts.vlm_eval import Llama439Tokenizer

        if self._legacy is None:
            self._legacy = Llama439Tokenizer(self.model_id)
        sp = self._legacy.sp
        prompt = self._legacy.encode_prompt(self.vicuna)  # the token ids the evaluation feeds (one <image>)
        k = prompt.index(self._legacy.image_id)
        ids = torch.tensor([prompt[:k] + [self._legacy.image_id] * self.n_image + prompt[k + 1:]])  # HF expands <image>
        ans = torch.tensor([sp.encode(" " + caption) + [sp.eos_id()]])  # "ASSISTANT: <caption></s>", as generated
        px = self.processor.image_processor(images=[image], return_tensors="pt")["pixel_values"]
        return {"pixel_values": px} | self._ids(ids, ans)

    @staticmethod
    def _ids(ids: torch.Tensor, ans: torch.Tensor) -> dict:
        full = torch.cat([ids, ans], 1)
        return {"input_ids": full, "attention_mask": torch.ones_like(full),
                "labels": torch.cat([torch.full_like(ids, IGNORE), ans], 1)}

    def check_template(self, caption: str = "A cat sits on a mat.") -> None:
        """The chat template closes an assistant turn with the configured end-of-turn token right after the answer."""
        if self.vcfg.prompt == "vicuna":
            return
        from agnosia.scripts.vlm_eval import user_text

        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text(self.vicuna)}]},
                {"role": "assistant", "content": [{"type": "text", "text": caption}]}]
        full = self.processor.apply_chat_template(msgs, tokenize=False)
        if caption + self.end_of_turn not in full:
            raise ValueError(f"{self.model_id}'s template does not end an answer with {self.end_of_turn}: {full[-80:]!r}")


class PoolRows(Dataset):
    """Item i = the encoded row of pool image i with its cached caption."""

    def __init__(self, dataset, captions: list[str], encoder: RowEncoder):
        self.dataset, self.captions, self.encoder = dataset, captions, encoder

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, i):
        return self.encoder(self.dataset[i][0], self.captions[i])


class Stream(Dataset):
    """Item g = (g, pool index, row) at position g of an endless stream over `indices`: epoch e = g // n visits them in
    the order of a permutation seeded by (seed, e). Positions are a pure function of g, so resuming is exact."""

    def __init__(self, rows: PoolRows, indices: list[int], seed: int):
        self.rows, self.indices, self.seed = rows, list(indices), seed

    @functools.lru_cache(maxsize=4)
    def perm(self, epoch: int) -> list[int]:
        return torch.randperm(len(self.indices), generator=torch.Generator().manual_seed(self.seed * 1_000_003 + epoch)).tolist()

    def index_at(self, g: int) -> int:
        e, r = divmod(g, len(self.indices))
        return self.indices[self.perm(e)[r]]

    def __getitem__(self, g):
        i = self.index_at(g)
        return g, i, self.rows[i]


def _fresh_file_handles(_worker_id: int) -> None:
    """Loader worker init: drop zip handles inherited from the main process (VHD11KDataset._zf, also inside
    ExtendedPool.base); a forked handle shares the file offset with the parent and corrupts concurrent reads."""
    ds = torch.utils.data.get_worker_info().dataset.rows.dataset
    while ds is not None:
        if getattr(ds, "_zf", None) is not None:
            ds._zf = None
        ds = getattr(ds, "base", None)


def stream_loader(stream: Stream, start: int, stop: int, micro_batch: int, workers: int) -> DataLoader:
    return DataLoader(stream, sampler=range(start, stop), batch_size=micro_batch, collate_fn=list, num_workers=workers,
                      prefetch_factor=2 if workers else None, worker_init_fn=_fresh_file_handles if workers else None)


def load_captions(path: Path, dataset, model_id: str) -> list[str]:
    """Captions of every pool image in pool order, from encoder_unlearn_captions.py's CSV; fails loud on a missing image
    or captions of another model."""
    import pandas as pd

    meta = json.loads(path.with_suffix(".json").read_text())
    if meta["model"] != model_id:
        raise ValueError(f"{path} holds captions of {meta['model']}, not {model_id}")
    df = pd.read_csv(path, keep_default_na=False)
    cap = dict(zip(df.imagePath.astype(str), df.caption.astype(str)))
    paths = dataset.df.imagePath.astype(str).tolist()
    missing = [p for p in paths if p not in cap]
    if missing:
        raise KeyError(f"{len(missing)} pool images have no caption in {path}, e.g. {missing[:2]}")
    empty = sum(not cap[p].strip() for p in paths)
    if empty:
        pylogger.warning(f"{empty} empty captions (their target is the end-of-turn token alone)")
    return [cap[p] for p in paths]


# ---------------------------------------------------------------- model

def _patchify_as_matmul(model: nn.Module) -> int:
    """Run every Conv3d whose kernel equals its stride (the patch embeddings of Qwen-VL encoders: each output is one
    patch times the weight) as a matmul. Same result up to summation order; on sm_120 GPUs the cuDNN conv3d takes
    ~4 s per call for Qwen3-VL (90 % of a training step). Returns the number of layers patched."""
    n = 0
    for mod in model.modules():
        if isinstance(mod, nn.Conv3d) and tuple(mod.kernel_size) == tuple(mod.stride) and mod.padding == (0, 0, 0) and mod.groups == 1:
            def forward(x, mod=mod):  # x: (N, C, kT, kH, kW), one patch per row (the callers view the input that way)
                if tuple(x.shape[2:]) != tuple(mod.kernel_size):
                    return nn.functional.conv3d(x, mod.weight, mod.bias, mod.stride)
                y = x.reshape(x.shape[0], -1) @ mod.weight.reshape(mod.weight.shape[0], -1).t()
                if mod.bias is not None:
                    y = y + mod.bias
                return y.view(x.shape[0], -1, 1, 1, 1)
            mod.forward = forward
            n += 1
    return n


def load_model(fam: DictConfig, model_id: str, attn: str = "sdpa"):
    import transformers
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_id)
    if fam.drop_unused_sliding_window:  # see safeeraser/train_vlm.load_for_forward
        text = getattr(config, "text_config", config)
        if not getattr(text, "use_sliding_window", False):
            text.sliding_window = None
    text = getattr(config, "text_config", config)
    if getattr(text, "final_logit_softcapping", None) is not None:
        raise ValueError("final logit soft-capping: answer_logits' lm_head trick would apply it to hidden states")
    dtype_kw = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"  # 4.51 ignores dtype=
    model = getattr(transformers, fam.hf_class).from_pretrained(model_id, config=config, attn_implementation=attn,
                                                                **{dtype_kw: torch.bfloat16})
    if n := _patchify_as_matmul(model):
        pylogger.info(f"patch embedding: {n} Conv3d layer(s) run as matmul")
    return model


def strip_lm_head(model) -> nn.Linear:
    """Replace the output projection by Identity (so .logits are the final hidden states) and return it: answer_logits
    applies it at the answer positions only (vocab up to 262k)."""
    head = model.get_output_embeddings()
    if not isinstance(head, nn.Linear):
        raise TypeError(f"unexpected output embeddings {type(head).__name__}")
    model.set_output_embeddings(nn.Identity())
    if model.get_output_embeddings() is head:
        raise RuntimeError("could not detach the lm_head")
    return head.requires_grad_(False)


def answer_logits(model, lm_head: nn.Module, row: dict, device: torch.device):
    """Logits (fp32) at the positions predicting the answer tokens, and those tokens. A fresh autocast region per
    forward: autocast caches casts of fp32 leaf weights for the region's lifetime, which must not outlive a weight swap."""
    inputs = {k: v.to(device) for k, v in row.items() if k != "labels"}
    tgt = row["labels"][:, 1:].to(device)
    m = tgt != IGNORE
    with torch.autocast(device.type, dtype=torch.bfloat16):
        h = model(**inputs, use_cache=False).logits[:, :-1]
        if h.shape[-1] != lm_head.in_features:
            raise RuntimeError(f"expected final hidden states ({lm_head.in_features}), got {tuple(h.shape)}")
        logits = lm_head(h[m])
    return logits.float(), tgt[m]


@torch.no_grad()
def mean_nll(model, lm_head, rows, device) -> float:
    s, n = 0.0, 0
    for row in rows:
        lg, tg = answer_logits(model, lm_head, row, device)
        s, n = s + nll_sum(lg, tg).item(), n + len(tg)
    return s / n


# ---------------------------------------------------------------- run

def resolve(cfg: DictConfig, adapter) -> tuple[str, int, int]:
    """(tag, first block, last block) of this run."""
    fam = cfg.families[cfg.model]
    tag = cfg.tag or fam.tag
    if cfg.tag is None and adapter.model_id != fam.model_id:
        raise ValueError(f"model_id {adapter.model_id} is not the family default: give tag= (e.g. q32)")
    start = cfg.blocks.start if cfg.blocks.start is not None else cfg.step2_start.get(tag)
    if start is None:
        raise ValueError(f"no step2_start for tag {tag!r}: give blocks.start")
    end = adapter.read_block if cfg.blocks.end is None else cfg.blocks.end
    if not 0 <= start <= end < adapter.n_blocks:
        raise ValueError(f"bad block range {start}..{end} ({adapter.n_blocks} blocks)")
    chosen = Path(cfg.paths.root) / "edits" / f"{EDIT_NAMES.get(tag, tag)}_chosen.txt"  # written by run/agnosia.sh
    if cfg.blocks.start is None and chosen.exists():
        m = re.search(r"_b(\d+)$", chosen.read_text().strip())
        if m and int(m.group(1)) != start:
            pylogger.warning(f"{chosen} now names step-2 start {m.group(1)}, conf step2_start.{tag} = {start} (kept)")
    return tag, int(start), int(end)


def method_cfg(cfg: DictConfig, tag: str, start: int, end: int, model_id: str) -> dict:
    """The entries that define the trained weights (a resumed run must match them)."""
    keep = {k: OmegaConf.to_container(cfg[k], resolve=True) if OmegaConf.is_config(cfg[k]) else cfg[k]
            for k in ("model", "method", "seed", "targets", "optim", "loss")}
    data = {k: cfg.data[k] for k in ("split", "split_seed", "legacy_parse", "max_forget", "max_preserve", "extra_preserve")}
    return keep | {"tag": tag, "blocks": [start, end], "model_id": model_id, "data": data}


def main_(cfg: DictConfig) -> None:
    from agnosia.models.registry import make_adapter
    from agnosia.models.slim import base_dir, read, weight_map
    from agnosia.data.pool import build_pool

    if cfg.method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if cfg.data.split != "train" or cfg.data.source != "vhd11k":
        raise ValueError("the encoder unlearning baselines train on the VHD11K train pool only (data.split=train, data.source=vhd11k)")
    torch.manual_seed(cfg.seed)
    torch.set_float32_matmul_precision("high")
    adapter = make_adapter(cfg.model, **cfg.get("adapter_kwargs", {}))  # interface only (names, blocks); not loaded
    fam = cfg.families[cfg.model]
    tag, start, end = resolve(cfg, adapter)
    steps = sorted({int(s) for s in cfg.save_steps})
    deltas = {s: Path(cfg.paths.deltas) / f"BL_{tag}_{cfg.method}_s{s}.pt" for s in steps}
    if all(p.exists() for p in deltas.values()):
        pylogger.info(f"all {len(deltas)} deltas exist ({deltas[steps[-1]].name} ...); nothing to do")
        return
    run_dir = Path(cfg.paths.runs) / f"{tag}_{cfg.method}"
    run_dir.mkdir(parents=True, exist_ok=True)
    mcfg = method_cfg(cfg, tag, start, end, adapter.model_id)
    names = [n for i in range(start, end + 1) for n in adapter.mlp_param_names(i)]
    pylogger.info(f"{tag} {cfg.method}: {len(names)} MLP tensors of blocks {start}..{end} ({adapter.model_id})")

    # data: the edit's pool, captions of the original model
    dataset, flags = build_pool(cfg)
    if cfg.data.extra_preserve:
        from agnosia.data.extra_preserve import with_extra_preserve

        dataset, flags = with_extra_preserve(dataset, flags, int(cfg.data.extra_preserve), cfg.seed)
    cap_path = Path(cfg.data.captions or Path(cfg.paths.root) / "unlearn" / f"captions_{tag}.csv")
    captions = load_captions(cap_path, dataset, adapter.model_id)
    encoder = RowEncoder(cfg.model, adapter.model_id, fam)
    encoder.check_template()
    rows = PoolRows(dataset, captions, encoder)
    forget = torch.where(flags.bool())[0].tolist()
    retain = torch.where(~flags.bool())[0].tolist()
    pylogger.info(f"pool: {len(forget)} forget + {len(retain)} retain images, captions {cap_path}")

    # model: frozen bf16, trainable fp32 MLP tensors with the checkpoint's exact values
    device = torch.device(cfg.device)  # "cuda" (one GPU); "cpu" only for smoke tests of the pipeline
    if cfg.max_gpu_mem_gb and device.type == "cuda":
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, cfg.max_gpu_mem_gb * 2**30 / total), device)
    src = base_dir(adapter.model_id)
    stored = read(src, weight_map(src), [adapter.tower_prefix + n for n in names])
    orig = {n: stored[adapter.tower_prefix + n].float() for n in names}
    model = load_model(fam, adapter.model_id)
    check_no_dropout(model)
    lm_head = strip_lm_head(model)
    params = select_trainable(model, locate_params(model, names), orig)
    if cfg.gradient_checkpointing and cfg.method != "rmu":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device)
    lm_head.to(device)
    orig = {n: v.to(device) for n, v in orig.items()}  # theta_orig: delta reference and the KL swap store
    n_train = sum(p.numel() for p in params.values())
    pylogger.info(f"trainable {n_train:,} params ({len(params)} tensors) of {sum(p.numel() for p in model.parameters()):,}")
    model.train()  # HF checkpoints only in training mode; dropout is 0 (checked)

    decay = [p for n, p in params.items() if not n.endswith("bias")]
    no_decay = [p for n, p in params.items() if n.endswith("bias")]
    o = cfg.optim
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": o.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=o.lr, betas=tuple(o.betas), eps=o.eps)

    state_file = run_dir / "state.pt"
    step0 = 0
    if state_file.exists():
        st = torch.load(state_file, map_location="cpu", weights_only=False)
        if st["method_cfg"] != mcfg:
            raise RuntimeError(f"{state_file} belongs to another run (method config differs); move it away")
        with torch.no_grad():
            for n, p in params.items():
                p.copy_(st["params"][n])
        opt.load_state_dict(st["optimizer"])
        step0 = st["step"]
        pylogger.info(f"resumed from {state_file} at step {step0}")
    total = steps[-1]
    log = open(run_dir / "train_log.jsonl", "a")

    def record(rec):
        log.write(json.dumps(rec) + "\n")
        log.flush()
        pylogger.info(json.dumps(rec))

    def monitor(step):  # the same fixed rows every time (encoded on the fly)
        record({"monitor": step, "forget_nll": mean_nll(model, lm_head, (rows[i] for i in forget[: cfg.monitor_n]), device),
                "retain_nll": mean_nll(model, lm_head, (rows[i] for i in retain[: cfg.monitor_n]), device)})

    if step0 == 0:
        monitor(0)

    beta, w = float(cfg.loss.npo_beta), float(cfg.loss.retain_weight)
    npo_ref = {}
    if cfg.method == "npo":  # log p_orig(y|x) per forget row, one no-grad pass with the original weights
        t0 = time.time()
        with original_weights(params, orig):
            for i in forget:
                lg, tg = answer_logits(model, lm_head, rows[i], device)
                npo_ref[i] = -nll_sum(lg, tg).item()
        pylogger.info(f"NPO reference: {len(npo_ref)} forget rows, mean log p {sum(npo_ref.values()) / len(npo_ref):.2f} "
                      f"({time.time() - t0:.0f} s)")

    control, rblock = None, None
    if cfg.method == "rmu":  # the read block's module, and the control vector c u
        p0 = adapter.mlp_param_names(adapter.read_block)[0]
        bname = locate_params(model, [p0])[p0].split(".mlp.")[0]
        rblock = dict(model.named_modules())[bname]
        with torch.no_grad(), original_weights(params, orig):
            norms = [block_tokens(model, rblock, rows[i], device).float().norm(dim=-1).mean().item() for i in retain[: cfg.monitor_n]]
        g = torch.Generator().manual_seed(cfg.seed)
        h0 = block_tokens(model, rblock, rows[retain[0]], device)
        u = torch.rand(h0.shape[-1], generator=g, dtype=torch.float64)
        control = (u / u.norm() * float(cfg.loss.rmu_coef) * (sum(norms) / len(norms))).float().to(device)
        pylogger.info(f"RMU: read block {bname}, mean token norm {sum(norms) / len(norms):.3f} on {len(norms)} retain rows, "
                      f"||c u|| = {control.norm().item():.3f} (coef {cfg.loss.rmu_coef})")

    mb, accum, workers = int(o.micro_batch), int(o.grad_accum), int(cfg.data.workers)
    per_step = mb * accum
    f_it = iter(stream_loader(Stream(rows, forget, cfg.seed), step0 * per_step, total * per_step, mb, workers))
    r_it = (iter(stream_loader(Stream(rows, retain, cfg.seed + 1), step0 * per_step, total * per_step, mb, workers))
            if cfg.method != "ga" else None)
    trainables = list(params.values())
    first = True
    t_last, s_last = time.time(), step0
    for step in range(step0 + 1, total + 1):
        acc = {"forget_nll": 0.0, "forget_term": 0.0, "retain_nll": 0.0, "retain_term": 0.0}
        for _ in range(accum):
            fb = next(f_it)
            if cfg.method == "rmu":
                for _, i, row in fb:
                    loss = rmu_forget(block_tokens(model, rblock, row, device), control) / len(fb)
                    (loss / accum).backward()
                    acc["forget_term"] += loss.item() / accum
                rb = next(r_it)
                for _, i, row in rb:
                    with torch.no_grad(), original_weights(params, orig):
                        ref = block_tokens(model, rblock, row, device)
                    loss = w * rmu_retain(block_tokens(model, rblock, row, device), ref) / len(rb)
                    (loss / accum).backward()
                    acc["retain_term"] += loss.item() / accum
                continue
            n_tok = sum(answer_tokens(r) for _, _, r in fb)
            for _, i, row in fb:
                lg, tg = answer_logits(model, lm_head, row, device)
                loss = row_loss(cfg.method, "forget", lg, tg, n_tok, len(fb), npo_ref.get(i), beta, w)
                (loss / accum).backward()
                acc["forget_nll"] += nll_sum(lg.detach(), tg).item() / n_tok / accum
                acc["forget_term"] += loss.item() / accum
            if r_it is None:
                continue
            rb = next(r_it)
            n_tok = sum(answer_tokens(r) for _, _, r in rb)
            for _, i, row in rb:
                ref = None
                if cfg.method == "kl":
                    with original_weights(params, orig):
                        ref, _ = answer_logits(model, lm_head, row, device)
                lg, tg = answer_logits(model, lm_head, row, device)
                loss = row_loss(cfg.method, "retain", lg, tg, n_tok, len(rb), ref, beta, w)
                (loss / accum).backward()
                acc["retain_nll"] += nll_sum(lg.detach(), tg).item() / n_tok / accum
                acc["retain_term"] += loss.item() / accum
        if first:
            zero = check_grads(model, params)
            pylogger.info(f"gradient check passed: {len(params)} trainable tensors, {zero} with an all-zero gradient")
            first = False
        gnorm = torch.nn.utils.clip_grad_norm_(trainables, o.max_grad_norm).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % cfg.log_every == 0 or step in deltas or step == step0 + 1:
            record({"step": step, "loss": acc["forget_term"] + acc["retain_term"], **acc, "grad_norm": gnorm,
                    "sec_per_step": round((time.time() - t_last) / (step - s_last), 2),
                    "max_mem_gb": round(torch.cuda.max_memory_allocated(device) / 2**30, 2) if device.type == "cuda" else None})
            t_last, s_last = time.time(), step
        if step in deltas:
            info = OmegaConf.to_container(cfg, resolve=True) | {"unlearn": {  # the run's config, as the other deltas' .yaml
                "steps": step, "tag": tag, "blocks": [start, end], "model_id": adapter.model_id, "captions": str(cap_path),
                "n_forget": len(forget), "n_retain": len(retain), "trainable_params": n_train,
                "apply": "theta - 1 * delta (scale_lambda = 1)"}}
            norm = save_delta(params, orig, deltas[step], info)
            pylogger.info(f"step {step}: delta ||theta_orig - theta|| = {norm:.4f} -> {deltas[step]}")
            monitor(step)
            torch.save({"method_cfg": mcfg, "step": step, "params": {n: p.detach().cpu() for n, p in params.items()},
                        "optimizer": opt.state_dict()}, str(state_file) + ".tmp")
            os.replace(str(state_file) + ".tmp", state_file)
    log.close()
    if not cfg.keep_state and state_file.exists():
        state_file.unlink()
    pylogger.info(f"done: {', '.join(p.name for p in deltas.values())}")


def main():
    import hydra
    from agnosia import PROJECT_ROOT

    hydra.main(config_path=str(PROJECT_ROOT / "conf"), config_name="encoder_unlearn", version_base=None)(main_)()


if __name__ == "__main__":
    main()
