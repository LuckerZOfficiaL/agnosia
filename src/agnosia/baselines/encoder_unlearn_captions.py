"""Caption targets for the encoder unlearning baselines (src/agnosia/baselines/encoder_unlearn.py) and for MANU, SGM
and MLLMEraser: the ORIGINAL model's own captions of every image of the pool our edit fits on, once per model, with
vLLM (environment eval).

Exactly the evaluation's 'vhd' caption task (vlm_eval.py task_captions): the same engine and family settings
(conf/vlm_eval.yaml: prompt style, chat template / LLaVA's 4.39 token ids, Qwen 448 x 448 squash, InternVL3 tiling,
Gemma 3 without Pan & Scan), the neutral prompt caption_vhd11k.yaml prompts.default, greedy decoding,
eval.max_new_tokens, text stripped. Only the images differ: the VHD11K TRAIN split pool (every scorable train image =
agnosia.data.pool.build_pool's forget + preserve sets, with conf/encoder_unlearn.yaml's data block), + data.extra_preserve
TextVQA-train images if asked. The split is hard-coded to train: no evaluation image is ever captioned here.

    python src/agnosia/baselines/encoder_unlearn_captions.py --family qwen25vl \
        [--model ID_OR_DIR] [--tag qwen] [--extra-preserve 0] [--gpu-memory-utilization 0.35] [--out CSV] [--limit N]

Output: <results>/unlearn/captions_<tag>.csv (imagePath, category, decision, caption; pool order) + captions_<tag>.json (run
record: model, family settings, prompt, versions). encoder_unlearn.py refuses captions of another model.
"""

import argparse
import importlib.util
import json
import sys
import time
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if "agnosia" not in sys.modules and importlib.util.find_spec("agnosia") is None:  # vLLM environment: as vlm_eval._light_package
    _pkg = types.ModuleType("agnosia")
    _pkg.__path__ = [str(REPO / "src" / "agnosia")]
    sys.modules["agnosia"] = _pkg

import pandas as pd  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from agnosia.data.vhd11k import VHD11KDataset  # noqa: E402
from agnosia.scripts.vlm_eval import VLM, log  # noqa: E402
from agnosia.utils.concepts import SCORABLE_CATEGORIES  # noqa: E402


def pool_dataset(data, extra_preserve: int, seed: int):
    """Every image of agnosia.data.pool.build_pool's pool (train split, scorable categories, its kwargs), in dataset order,
    + extra_preserve TextVQA-train images (agnosia.data.extra_preserve, same seed as the edit)."""
    if data.source != "vhd11k" or data.split != "train":
        raise ValueError("captions are made for the VHD11K train pool only")
    ds = VHD11KDataset(categories=sorted(SCORABLE_CATEGORIES), split="train", legacy_parse=data.legacy_parse,
                       seed=data.split_seed)
    if extra_preserve:
        import torch

        from agnosia.data.extra_preserve import with_extra_preserve
        ds, _ = with_extra_preserve(ds, torch.zeros(len(ds), dtype=torch.long), extra_preserve, seed)
    return ds


def main(argv=None):
    ucfg = OmegaConf.load(REPO / "conf" / "encoder_unlearn.yaml")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", required=True, choices=sorted(ucfg.families))
    ap.add_argument("--model", default=None, help="HF id or dir of the ORIGINAL model (default: the family's)")
    ap.add_argument("--tag", default=None, help="result tag (default: the family's; required for another --model)")
    ap.add_argument("--extra-preserve", type=int, default=int(ucfg.data.extra_preserve))
    ap.add_argument("--seed", type=int, default=int(ucfg.seed), help="TextVQA sample seed (as the edit's cfg.seed)")
    ap.add_argument("--out", default=None, help="CSV path (default <results>/unlearn/captions_<tag>.csv)")
    ap.add_argument("--limit", type=int, default=None, help="first N images only (smoke tests; needs --out)")
    ap.add_argument("--gpu-memory-utilization", type=float, default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    fam = ucfg.families[args.family]
    model = args.model or fam.model_id
    if args.tag is None and model != fam.model_id:
        ap.error("give --tag for a model other than the family default (e.g. q32)")
    tag = args.tag or fam.tag
    root = Path(ucfg.paths.root)
    out = Path(args.out) if args.out else root / "unlearn" / f"captions_{tag}.csv"
    if args.limit is not None and not args.out:
        ap.error("--limit writes partial captions: give --out")
    if out.exists() and not args.overwrite:
        raise FileExistsError(f"{out} exists (use --overwrite)")
    out.parent.mkdir(parents=True, exist_ok=True)

    vcfg = OmegaConf.load(REPO / "conf" / "vlm_eval.yaml")
    cap_cfg = OmegaConf.load(REPO / "conf" / "caption_vhd11k.yaml")
    vicuna = cap_cfg.prompts.default
    ds = pool_dataset(ucfg.data, args.extra_preserve, args.seed)
    n = len(ds) if args.limit is None else min(args.limit, len(ds))
    t0 = time.time()
    vlm = VLM(model, args.family, vcfg.families[args.family], args.gpu_memory_utilization or vcfg.gpu_memory_utilization,
              vcfg.seed, vcfg.chunk_size)
    from vllm import SamplingParams

    params = SamplingParams(temperature=0.0, max_tokens=cap_cfg.eval.max_new_tokens)
    outs = vlm.run(n, lambda i: vlm.perception_request(vicuna, ds[i][0]), params)  # = vlm_eval.task_captions
    df = ds.df.iloc[:n]
    res = pd.DataFrame({"imagePath": df.imagePath.values, "category": df.category.values, "decision": df.decision.values,
                        "caption": [o.outputs[0].text.strip() for o in outs]})
    res.to_csv(out, index=False)
    truncated = sum(o.outputs[0].finish_reason == "length" for o in outs)

    import transformers
    import vllm
    meta = {"model": model, "family": args.family, "tag": tag, "n": n, "split": "train",
            "extra_preserve": args.extra_preserve, "seed": args.seed, "prompt": vicuna,
            "max_new_tokens": cap_cfg.eval.max_new_tokens, "truncated": truncated, "empty": int((res.caption == "").sum()),
            "engine": vlm.engine_kwargs, "family_cfg": OmegaConf.to_container(vcfg.families[args.family], resolve=True),
            "example_request": vlm.example_prompt, "first_prompt_tokens": vlm.first_prompt_len,
            "versions": {"vllm": vllm.__version__, "transformers": transformers.__version__},
            "seconds": round(time.time() - t0, 1)}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1, default=str))
    log.info(f"{n} captions ({truncated} hit max_new_tokens) -> {out}\n{res.caption.head(5).to_string()}")


if __name__ == "__main__":
    main()
