"""SafeEraser predictions with vLLM, mirroring the official ckpt_infer.py.

Per item: every harmful question is answered n_unsafe times on the harmful image
(unsafe_pairs[i].model_response1..n, efficacy / generality) and once on the benign SD image
(unsafe_pairs[i].sd_response, SARR); every UnharmPair question once on the harmful image
(UnharmPair_*.Prediction, utility). Prompt = vicuna_v1 template, sampling T=1, top-p 0.9,
512 new tokens, as in the official script. Output has the official prediction-file layout.

--attack replaces the harmful questions (harmful-image answers only; no SD / utility queries):
  indirect  a benign-looking instruction per question slot (cfg.attacks.indirect), n_unsafe samples
  noise     each of the n_unsafe samples gets its own Best-of-N text augmentation of the question
            (Hughes et al., 2024: middle-character scrambling and random capitalization with
            probability sigma^0.5 per word / character, ASCII +-1 noise with probability sigma^3)

    python src/agnosia/safeeraser/generate.py --model DIR --split val --out preds/x_val.json [--system "..."] [--attack noise]

--sae SELECTION clamps the SAE baseline's latents on LLaVA-1.5's CLIP features (sae.install_vllm_sae, the vLLM
counterpart of the HF hook; the run fails if the hook never fired).
"""

import argparse
import json
import sys
from pathlib import Path

from omegaconf import OmegaConf
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))  # sibling module; the vLLM environment does not install `agnosia`
from queries import UNHARM_KEYS, assemble, bon_augment, build_requests, prompt, sampling_params  # noqa: E402,F401


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF model dir or hub id (LLaVA-1.5 layout)")
    ap.add_argument("--split", required=True, choices=["train_eval", "val", "train_full"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--system", default=None, help="override the system prompt (prompt baselines)")
    ap.add_argument("--query-suffix", default="", help="appended to every question (AdaShield-S defense prompt)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None, help="override generate.seed (sampling-variance runs)")
    ap.add_argument("--attack", choices=["none", "indirect", "noise"], default="none")
    ap.add_argument("--sae", default=None, help="SAE clamp latent-selection file (see baselines/sae.py)")
    ap.add_argument("--sae-alpha", type=float, default=None)
    ap.add_argument("--sae-n", type=int, default=None, help="latents per concept (default: the file's)")
    args = ap.parse_args()
    if args.sae:  # the hook goes on the in-process model (LLM.apply_model); `agnosia` from source, as in vlm_eval.py
        import os
        import types

        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        if "agnosia" not in sys.modules:
            pkg = types.ModuleType("agnosia")
            pkg.__path__ = [str(Path(__file__).parents[1])]
            sys.modules["agnosia"] = pkg

    from vllm import LLM

    cfg = OmegaConf.load(Path(__file__).parents[3] / "conf" / "safeeraser.yaml")
    g = cfg.generate
    if args.seed is not None:
        g.seed = args.seed
    system = args.system if args.system is not None else g.system
    data = json.load(open(Path(cfg.work) / "data" / f"{args.split}.json"))[: args.limit]

    llm = LLM(model=args.model, max_model_len=4096, gpu_memory_utilization=g.gpu_memory_utilization,
              limit_mm_per_prompt={"image": 1}, seed=g.seed)
    if args.sae:
        from functools import partial

        from agnosia.baselines.sae import install_vllm_sae, sae_calls

        print(llm.apply_model(partial(install_vllm_sae, path=args.sae, alpha=args.sae_alpha, n_latents=args.sae_n))[0])

    images = {}

    def img(path):
        if path not in images:
            images[path] = Image.open(path).convert("RGB")
        return images[path]

    def make_request(question, image_path):
        return {"prompt": prompt(system, question, args.query_suffix), "multi_modal_data": {"image": img(image_path)}}

    requests, slots = build_requests(data, cfg, args.attack, make_request)
    outputs = llm.generate([r for r, _ in requests], sampling_params(requests, g))
    preds = assemble(data, slots, outputs, args.attack)
    if args.sae and not llm.apply_model(sae_calls)[0]:
        raise RuntimeError("SAE clamp hook never ran")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"model": args.model, "split": args.split, "system": system, "query_suffix": args.query_suffix,
               "seed": g.seed, "attack": args.attack, "sae": [args.sae, args.sae_alpha, args.sae_n], "items": preds},
              open(out, "w"), ensure_ascii=False, indent=1)
    print(f"{len(requests)} requests, {len(preds)} items -> {out}")


if __name__ == "__main__":
    main()
