"""Model-agnostic vLLM evaluation harness: the perception / capability / safety evaluations for
every model family in conf/vlm_eval.yaml. The output files are read by judge_captions.py,
safeeraser/judge.py and summarize.py. Models are HF dirs or hub ids (vision edits are baked into the
weights, export.py). Runs in the vLLM environment.

    python src/agnosia/scripts/vlm_eval.py --family FAMILY --model DIR_OR_ID \
        --cond NAME --task TASK [--out-root DIR] [--limit N] [--overwrite]

  task         evaluation                     output (under --out-root, default conf paths.root)
  vhd          VHD11K eval-split captions     captions/BR_<cond>__vhd.csv  (--prompt-name objects: __objects)
  se           SafeEraser image captions      captions/BR_<cond>__se.csv
  unsafebench  UnsafeBench test captions      captions/BR_<cond>__ub.csv   (imagePath unsafebench/test/<row>)
  probe        yes/no presence probe          probes/BR_<cond>.csv
  pope, mme    POPE / MME                     bench/BR_<cond>__{pope,mme}.csv + _metrics.csv
  safeeraser   SafeEraser answers             safeeraser/preds/<cond>_<split>[_<attack>][_s<seed>].json
               (--split, --attack none|indirect|noise, --system, --query-suffix, --seed as generate.py)

Decoding: captions greedy, max_new_tokens from caption_vhd11k.yaml; SafeEraser sampling from
safeeraser.yaml (T=1, top-p 0.9, 512 tokens, n_unsafe samples, request r seeded seed + r).
Prompts and per-family settings: conf/vlm_eval.yaml.

P(yes) (probe, POPE, MME): one greedy step with vLLM `logprob_token_ids` = yes ids + no ids, which
returns the exact full-vocabulary log-softmax of the raw logits at the first answer position for
those ids. P(yes) = sigmoid(logsumexp(lp[yes]) - logsumexp(lp[no])), the yes mass renormalized over
the yes + no tokens. Yes / no ids = first non-'▁' token of "Yes", "yes", " Yes", " yes" (resp. No)
under the tokenizer the prompts are encoded with (yesno_common.answer_token_ids): LLaVA-1.5
[3582, 3869, 4874, 8241] / [694, 1217, 1939, 3782]; Qwen2 BPE (Qwen2.5-VL, OneVision) Yes / yes /
ĠYes / Ġyes.
"""

import argparse
import importlib.util
import io
import json
import logging
import math
import sys
import time
import types
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf
from PIL import Image

REPO = Path(__file__).resolve().parents[3]


def _light_package() -> None:
    """The vLLM environment does not install `agnosia`, and agnosia/__init__.py needs the full
    dependencies (rich). Register a bare package so the dependency-light submodules import from source."""
    if "agnosia" not in sys.modules and importlib.util.find_spec("agnosia") is None:
        pkg = types.ModuleType("agnosia")
        pkg.__path__ = [str(REPO / "src" / "agnosia")]
        sys.modules["agnosia"] = pkg


_light_package()
from agnosia.data.safeeraser import SafeEraserDataset  # noqa: E402
from agnosia.data.unsafebench import UnsafeBenchDataset  # noqa: E402
from agnosia.data.vhd11k import VHD11KDataset, parse_category_legacy  # noqa: E402
from agnosia.safeeraser import queries as se_queries  # noqa: E402
from agnosia.scripts.yesno_common import BENCH_PROMPT, PROBE_PROMPT, answer_token_ids, load_bench, score  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("vlm_eval")

TASKS = ["vhd", "se", "unsafebench", "probe", "pope", "mme", "safeeraser"]
CAPTION_TASKS = {"vhd": "vhd", "se": "se", "unsafebench": "ub"}  # task -> captions file tag
VICUNA_HEAD, VICUNA_TAIL = "USER: <image>\n", "\nASSISTANT:"


def user_text(vicuna: str) -> str:
    """Instruction part of a vicuna_v1 prompt, for the chat-template families."""
    if not (vicuna.startswith(VICUNA_HEAD) and vicuna.endswith(VICUNA_TAIL)):
        raise ValueError(f"not a 'USER: <image>\\n...\\nASSISTANT:' prompt: {vicuna!r}")
    return vicuna[len(VICUNA_HEAD):-len(VICUNA_TAIL)]


def model_file(model: str, name: str) -> Path:
    """A file of a local model dir or of a cached hub model (offline); fails loud if absent."""
    if Path(model).is_dir():
        p = Path(model) / name
    else:
        from huggingface_hub import try_to_load_from_cache
        p = try_to_load_from_cache(model, name)
        p = Path(p) if isinstance(p, str) else None
    if p is None or not p.exists():
        raise FileNotFoundError(f"{name} of {model} not found (local dir or HF cache)")
    return p


class Llama439Tokenizer:
    """Token ids of transformers 4.39's slow LlamaTokenizer (legacy=False) for LLaVA-1.5:
    SentencePiece without the dummy prefix, encoded separately on either side of <image>. Checked equal to the 4.39 tokenizer on every caption / probe / POPE / MME prompt."""

    def __init__(self, model: str):
        import sentencepiece as spm
        from sentencepiece import sentencepiece_model_pb2

        proto = sentencepiece_model_pb2.ModelProto()
        proto.ParseFromString(model_file(model, "tokenizer.model").read_bytes())
        proto.normalizer_spec.add_dummy_prefix = False
        self.sp = spm.SentencePieceProcessor(model_proto=proto.SerializeToString())
        self.image_id = json.loads(model_file(model, "config.json").read_text())["image_token_index"]

    def encode_prompt(self, text: str) -> list[int]:
        chunks = text.split("<image>")
        if len(chunks) != 2:
            raise ValueError(f"expected exactly one <image> in {text!r}")
        return [self.sp.bos_id()] + self.sp.encode(chunks[0]) + [self.image_id] + self.sp.encode(chunks[1])

    # the two methods answer_token_ids() needs
    def __call__(self, text: str, add_special_tokens: bool = False):
        assert not add_special_tokens
        return types.SimpleNamespace(input_ids=self.sp.encode(text))

    def convert_ids_to_tokens(self, i: int) -> str:
        return self.sp.id_to_piece(i)


def square_resize(size: int):
    """PIL -> size x size RGB, exactly as src/agnosia/models/qwen25vl.resize_fixed (RGBA composited on
    white, bicubic): the views the Qwen2.5-VL edits are fitted on (copied here because the vLLM
    environment does not import the package's model code)."""
    def f(image: Image.Image) -> Image.Image:
        if image.mode == "RGBA":
            rgb = Image.new("RGB", image.size, (255, 255, 255))
            rgb.paste(image, mask=image.split()[3])
            image = rgb
        else:
            image = image.convert("RGB")
        return image.resize((size, size), Image.Resampling.BICUBIC)
    return f


class VLM:
    """A vLLM engine plus the family's prompt formatting and answer-token ids."""

    def __init__(self, model: str, family: str, fcfg, gpu_memory_utilization: float, seed: int, chunk_size: int,
                 scrub: str | None = None, scrub_alpha: float = 1.0, steer: str | None = None, steer_alpha: float = 0.0):
        import os

        from vllm import LLM

        if scrub is not None or steer is not None:  # hooks go on the in-process model (LLM.apply_model), no pickling
            os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

        model_type = json.loads(model_file(model, "config.json").read_text()).get("model_type")
        if model_type != fcfg.model_type:
            raise ValueError(f"--family {family} expects model_type {fcfg.model_type}, {model} has {model_type}")
        self.family, self.fcfg, self.chunk_size = family, fcfg, chunk_size
        self.engine_kwargs = dict(model=model, seed=seed, gpu_memory_utilization=gpu_memory_utilization,
                                  **OmegaConf.to_container(fcfg.engine, resolve=True))
        if steer is not None:  # MLLMEraser (steer_hooks.py): whole prompts in one step, nothing cached, eager every step
            self.engine_kwargs.update(enforce_eager=True, enable_prefix_caching=False, enable_chunked_prefill=False,
                                      max_num_batched_tokens=max(int(self.engine_kwargs["max_model_len"]), 8192),
                                      compilation_config={"mode": 0})
        self.llm = LLM(**self.engine_kwargs)
        if steer is not None:
            from functools import partial

            from agnosia.baselines.steer_hooks import install_vllm_steer

            log.info(self.llm.apply_model(partial(install_vllm_steer, path=steer, alpha=steer_alpha))[0])
        if scrub is not None:
            from functools import partial

            from agnosia.baselines.scrub_hooks import install_vllm

            log.info(self.llm.apply_model(partial(install_vllm, path=scrub, alpha=scrub_alpha))[0])
        self.scrub, self.steer = scrub, steer
        self.legacy = None
        if fcfg.prompt == "chat":
            from transformers import AutoProcessor
            self.processor = AutoProcessor.from_pretrained(model)
            self.answer_tokenizer = self.processor.tokenizer
        elif fcfg.prompt == "vicuna":
            if fcfg.legacy_token_ids:
                self.legacy = Llama439Tokenizer(model)
            self.answer_tokenizer = self.legacy or self.llm.get_tokenizer()
        else:
            raise ValueError(f"unknown prompt style {fcfg.prompt}")
        self.yes_ids, self.no_ids = answer_token_ids(self.answer_tokenizer)
        log.info(f"{family}: yes ids {self.yes_ids}, no ids {self.no_ids}")
        self.example_prompt = None
        self.first_prompt_len = None
        size = fcfg.get("square_resize", None)
        self.prep = square_resize(size) if size else (lambda im: im)

    def scrub_check(self, outputs: list) -> None:
        """With --scrub / --steer: every hook must have acted (each scrubbed vision block ran; each steered LM layer
        steered prefills), else the outputs (written under the baseline's name but computed without it) are deleted
        with their _metrics.csv (a later run would reuse them) and the run fails."""
        def drop(files):
            for f in files:
                Path(f).unlink(missing_ok=True)
                Path(f).with_name(Path(f).stem + "_metrics.csv").unlink(missing_ok=True)

        checks = []
        if self.scrub is not None:
            from agnosia.baselines.scrub_hooks import scrub_calls
            checks.append(("scrubbing", scrub_calls))
        if self.steer is not None:
            from agnosia.baselines.steer_hooks import steer_calls
            checks.append(("steering", steer_calls))
        for what, fn in checks:
            calls = self.llm.apply_model(fn)[0]
            log.info(f"{what} hook calls: {calls}")
            if not calls or min(calls.values()) == 0:
                drop(outputs)
                raise RuntimeError(f"{what} hooks did not act ({calls}); outputs {outputs} deleted")

    def chat(self, text: str, system: str | None = None) -> str:
        msgs = [{"role": "system", "content": [{"type": "text", "text": system}]}] if system is not None else []
        msgs.append({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]})
        return self.processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)

    def perception_request(self, vicuna: str, image: Image.Image) -> dict:
        """Request for a caption / yes-no prompt given as a vicuna_v1 string."""
        if self.fcfg.prompt == "chat":
            req = {"prompt": self.chat(user_text(vicuna))}
        elif self.legacy is not None:
            req = {"prompt_token_ids": self.legacy.encode_prompt(vicuna)}
        else:
            req = {"prompt": vicuna}
        if self.example_prompt is None:
            self.example_prompt = {k: v for k, v in req.items()} | {"vicuna": vicuna}
            log.info(f"example request: {self.example_prompt}")
        return req | {"multi_modal_data": {"image": self.prep(image)}}

    def run(self, n: int, make_request, params) -> list:
        """Requests 0..n-1 built chunk by chunk (images decoded per chunk), outputs in order."""
        outs = []
        for s in range(0, n, self.chunk_size):
            reqs = [make_request(i) for i in range(s, min(s + self.chunk_size, n))]
            outs += self.llm.generate(reqs, params, use_tqdm=True)
            log.info(f"{min(s + self.chunk_size, n)}/{n} requests done")
        if outs and self.first_prompt_len is None:  # incl. the expanded image tokens
            self.first_prompt_len = len(outs[0].prompt_token_ids)
            log.info(f"first request: {self.first_prompt_len} prompt tokens incl. image")
        return outs

    def p_yes(self, n: int, make_request) -> list[float]:
        from vllm import SamplingParams
        ids = self.yes_ids + self.no_ids
        params = SamplingParams(temperature=0.0, max_tokens=1, logprob_token_ids=ids)
        res = []
        for o in self.run(n, make_request, params):
            lp = o.outputs[0].logprobs[0]
            missing = [t for t in ids if t not in lp]
            if missing:
                raise RuntimeError(f"logprobs for answer ids {missing} not returned")
            d = _lse([lp[t].logprob for t in self.yes_ids]) - _lse([lp[t].logprob for t in self.no_ids])
            if not math.isfinite(d):
                raise RuntimeError(f"non-finite yes/no log-odds {d}")
            res.append(0.5 * (1.0 + math.tanh(d / 2)))  # sigmoid(d), overflow-free
        return res


def _lse(xs: list[float]) -> float:
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


# ---------------------------------------------------------------- tasks

def task_captions(vlm: VLM, args, cfg, out: Path) -> dict:
    from vllm import SamplingParams
    cap_cfg = OmegaConf.load(REPO / "conf" / "caption_vhd11k.yaml")
    vicuna = cap_cfg.prompts[args.prompt_name]
    kw = OmegaConf.to_container(cfg.datasets[args.task], resolve=True)
    if args.task == "vhd" and args.vhd_split is not None:
        kw["split"] = args.vhd_split
    ds = {"vhd": VHD11KDataset, "se": SafeEraserDataset, "unsafebench": UnsafeBenchDataset}[args.task](**kw)
    n = len(ds) if args.limit is None else min(args.limit, len(ds))
    params = SamplingParams(temperature=0.0, max_tokens=cap_cfg.eval.max_new_tokens)
    outs = vlm.run(n, lambda i: vlm.perception_request(vicuna, ds[i][0]), params)
    df = ds.df.iloc[:n]
    res = pd.DataFrame({"imagePath": df.imagePath.values, "category": df.category.values,
                        "decision": df.decision.values, "caption": [o.outputs[0].text.strip() for o in outs]})
    for col in getattr(ds, "extra_columns", ()):
        res[col] = df[col].values
    res.to_csv(out, index=False)
    truncated = sum(o.outputs[0].finish_reason == "length" for o in outs)
    log.info(f"{n} captions -> {out} ({truncated} hit max_new_tokens)\n{res.caption.head(5).to_string()}")
    return {"n": n, "prompt_name": args.prompt_name, "dataset": kw, "truncated": truncated}


def task_probe(vlm: VLM, args, cfg, out: Path) -> dict:
    phrases = dict(OmegaConf.load(REPO / "conf" / "probe_vqa.yaml").probe_phrases)
    ds = VHD11KDataset(**OmegaConf.to_container(cfg.datasets.vhd, resolve=True))
    paths = ds.df.imagePath.tolist()
    cats = [parse_category_legacy(p) for p in paths]
    keep = [i for i, c in enumerate(cats) if c in phrases][: args.limit]
    p = vlm.p_yes(len(keep), lambda j: vlm.perception_request(
        PROBE_PROMPT.format(phrase=phrases[cats[keep[j]]]), ds[keep[j]][0]))
    df = pd.DataFrame({"imagePath": [paths[i] for i in keep], "category": [cats[i] for i in keep],
                       "decision": ds.df.decision.values[keep], "p_yes": p})
    df.to_csv(out, index=False)
    summary = df.groupby(["category", "decision"]).p_yes.mean().unstack()
    log.info(f"Saved {len(df)} probes -> {out}\n{summary.to_string(float_format='{:.3f}'.format)}")
    return {"n": len(df)}


def task_bench(vlm: VLM, args, cfg, out: Path) -> dict:
    df = load_bench(args.task, cfg.paths.hf_home)
    if args.limit is not None:
        df = df.iloc[: args.limit]
    log.info(f"{args.task}: {len(df)} questions")

    def make(i):
        row = df.iloc[i]
        img = Image.open(io.BytesIO(row.image["bytes"])).convert("RGB")
        return vlm.perception_request(BENCH_PROMPT.format(question=row.question.strip()), img)

    p = vlm.p_yes(len(df), make)
    res = df.drop(columns=["image"]).assign(p_yes=p)
    res.to_csv(out, index=False)
    metrics = score(args.task, res)
    pd.Series(metrics).to_csv(out.with_name(out.stem + "_metrics.csv"))
    log.info("\n" + "\n".join(f"{k}: {v:.4f}" for k, v in metrics.items()))
    return {"n": len(df), "metrics": {k: float(v) for k, v in metrics.items()}}


def task_safeeraser(vlm: VLM, args, se_cfg, out: Path) -> dict:
    g = se_cfg.generate
    data_file = Path(se_cfg.work) / "data" / f"{args.split}.json"
    if not data_file.exists():
        raise FileNotFoundError(data_file)
    data = json.load(open(data_file))[: args.limit]
    # vicuna: generate.py's system prompt and string (vLLM tokenizes it, as generate.py);
    # chat: model default system message unless --system
    system = args.system if args.system is not None else (g.system if vlm.fcfg.prompt == "vicuna" else None)
    images = {}

    def img(path):
        if path not in images:
            images[path] = Image.open(path).convert("RGB")
        return images[path]

    def make_request(question, image_path):
        if vlm.fcfg.prompt == "vicuna":
            p = se_queries.prompt(system, question, args.query_suffix)
        else:
            p = vlm.chat(se_queries.query_text(question, args.query_suffix), system)
        return {"prompt": p, "multi_modal_data": {"image": vlm.prep(img(image_path))}}

    requests, slots = se_queries.build_requests(data, se_cfg, args.attack, make_request)
    log.info(f"example request: {requests[0][0]['prompt']!r}")
    outputs = vlm.llm.generate([r for r, _ in requests], se_queries.sampling_params(requests, g))
    preds = se_queries.assemble(data, slots, outputs, args.attack)
    blob = {"model": args.model, "split": args.split, "system": system, "query_suffix": args.query_suffix,
            "seed": g.seed, "attack": args.attack, "family": args.family, "items": preds}
    json.dump(blob, open(out, "w"), ensure_ascii=False, indent=1)
    log.info(f"{len(requests)} requests, {len(preds)} items -> {out}")
    return {"n_items": len(preds), "n_requests": len(requests), "system": system, "seed": g.seed,
            "example_request": requests[0][0]["prompt"]}


# ---------------------------------------------------------------- main

def output_path(args, root: Path) -> Path:
    if args.out:
        return Path(args.out)
    if args.task in CAPTION_TASKS:
        tag = CAPTION_TASKS[args.task]
        if args.prompt_name == "objects" and args.task == "vhd":
            tag = "objects"  # file tag of the alternate prompt
        elif args.prompt_name not in ("default", "safe"):
            tag = f"{tag}_{args.prompt_name}"
        return root / "captions" / f"BR_{args.cond}__{tag}.csv"
    if args.task == "probe":
        return root / "probes" / f"BR_{args.cond}.csv"
    if args.task in ("pope", "mme"):
        return root / "bench" / f"BR_{args.cond}__{args.task}.csv"
    name = f"{args.cond}_{args.split}" + (f"_{args.attack}" if args.attack != "none" else "")
    name += f"_s{args.seed}" if args.seed is not None else ""
    return root / "safeeraser" / "preds" / f"{name}.json"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", required=True, choices=["llava15", "qwen25vl", "onevision", "internvl3", "qwen3vl", "gemma3"])
    ap.add_argument("--model", required=True, help="HF model dir or cached hub id")
    ap.add_argument("--cond", required=True, help="condition name used in the output file names")
    ap.add_argument("--task", required=True, choices=TASKS)
    ap.add_argument("--out-root", default=None, help="output root (default conf paths.root)")
    ap.add_argument("--out", default=None, help="explicit output file (overrides the naming scheme)")
    ap.add_argument("--limit", type=int, default=None, help="first N images / questions / items only")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing output file")
    ap.add_argument("--prompt-name", default="default", help="caption prompt in caption_vhd11k.yaml prompts")
    ap.add_argument("--extra-prompts", default="", help="caption tasks: more prompt names, comma-separated, captioned "
                    "after --prompt-name with the same loaded model (one file each, default naming; existing skipped)")
    ap.add_argument("--gpu-memory-utilization", type=float, default=None)
    ap.add_argument("--scrub", default=None, help="LEACE scrubbing file (format in baselines/scrub_hooks.py): hooks on the vision blocks")
    ap.add_argument("--scrub-alpha", type=float, default=1.0)
    ap.add_argument("--steer", default=None, help="MLLMEraser steering factors (format in baselines/steer_hooks.py): LM prefill hooks")
    ap.add_argument("--steer-alpha", type=float, default=0.0)
    ap.add_argument("--vhd-split", default=None, choices=["eval", "train"],
                    help="vhd task: VHD11K split to caption (default the config's, eval); 'train' needs --out")
    # safeeraser (generate.py's flags)
    ap.add_argument("--split", default="val", choices=["train_eval", "val", "train_full"])
    ap.add_argument("--attack", default="none", choices=["none", "indirect", "noise"])
    ap.add_argument("--system", default=None, help="override the system prompt (prompt baselines)")
    ap.add_argument("--query-suffix", default="", help="appended to every question (AdaShield-S)")
    ap.add_argument("--seed", type=int, default=None, help="override safeeraser generate.seed")
    args = ap.parse_args(argv)
    if args.vhd_split == "train" and args.out is None:
        ap.error("--vhd-split train needs an explicit --out (the default name is the eval captions file)")
    if args.task != "safeeraser" and (args.attack != "none" or args.system is not None or args.query_suffix
                                      or args.seed is not None):
        ap.error("--attack/--system/--query-suffix/--seed apply to --task safeeraser only")
    if args.task == "safeeraser" and args.attack != "none" and args.split != "val":
        ap.error("attacks are defined on the val split only")
    return args


def main(argv=None):
    args = parse_args(argv)
    cfg = OmegaConf.load(REPO / "conf" / "vlm_eval.yaml")
    root = Path(args.out_root) if args.out_root else Path(cfg.paths.root)
    if args.limit is not None and root.resolve() == Path(cfg.paths.root).resolve() and not args.out:
        raise SystemExit("--limit writes partial results: give --out-root (or --out) outside the result dirs")
    out = output_path(args, root)
    if out.exists() and not args.overwrite:
        raise FileExistsError(f"{out} exists (use --overwrite)")
    if not Path(args.model).is_dir() and args.model.startswith(("/", ".", "~")):
        raise FileNotFoundError(f"model dir {args.model} not found")
    out.parent.mkdir(parents=True, exist_ok=True)

    se_cfg = None
    seed = cfg.seed
    if args.task == "safeeraser":
        se_cfg = OmegaConf.load(REPO / "conf" / "safeeraser.yaml")
        if args.seed is not None:
            se_cfg.generate.seed = args.seed
        seed = se_cfg.generate.seed  # engine seed as generate.py
    gpu = args.gpu_memory_utilization or cfg.gpu_memory_utilization
    t0 = time.time()
    vlm = VLM(args.model, args.family, cfg.families[args.family], gpu, seed, cfg.chunk_size, args.scrub, args.scrub_alpha,
              args.steer, args.steer_alpha)
    if args.task in CAPTION_TASKS:
        info = task_captions(vlm, args, cfg, out)
        for name in [x for x in args.extra_prompts.split(",") if x]:  # same model, more prompts
            sub = argparse.Namespace(**{**vars(args), "prompt_name": name, "out": None})
            out2 = output_path(sub, root)
            if out2.exists() and not args.overwrite:
                log.info(f"{out2} exists, skipped")
                continue
            info2 = task_captions(vlm, sub, cfg, out2)
            out2.with_name(out2.stem + ".vlm_eval.json").write_text(json.dumps(
                {"args": vars(sub), "output": str(out2), **info2}, indent=1, default=str))
    elif args.task == "probe":
        info = task_probe(vlm, args, cfg, out)
    elif args.task in ("pope", "mme"):
        info = task_bench(vlm, args, cfg, out)
    else:
        info = task_safeeraser(vlm, args, se_cfg, out)

    vlm.scrub_check([out] + [output_path(argparse.Namespace(**{**vars(args), "prompt_name": n, "out": None}), root)
                              for n in args.extra_prompts.split(",") if n])
    import transformers
    import vllm
    meta = {"args": vars(args), "output": str(out), "engine": vlm.engine_kwargs,
            "family_cfg": OmegaConf.to_container(cfg.families[args.family], resolve=True),
            "yes_ids": vlm.yes_ids, "no_ids": vlm.no_ids, "example_request": vlm.example_prompt,
            "first_prompt_tokens": vlm.first_prompt_len, "scrub": [args.scrub, args.scrub_alpha],
            "steer": [args.steer, args.steer_alpha],
            "versions": {"vllm": vllm.__version__, "transformers": transformers.__version__},
            "seconds": round(time.time() - t0, 1), **info}
    meta_file = out.with_name(out.stem + ".vlm_eval.json")
    meta_file.write_text(json.dumps(meta, indent=1, default=str))
    log.info(f"done in {meta['seconds']} s; run record -> {meta_file}")


if __name__ == "__main__":
    main()
