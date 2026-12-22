# Agnosia

[![Project Page](https://img.shields.io/badge/Project-Page-1F5FBF?style=for-the-badge)](https://luckerzofficial.github.io/agnosia)
[![Paper](https://img.shields.io/badge/arXiv-2612.25035-B31B1B?style=for-the-badge)](https://arxiv.org/abs/2612.25035)

Code for **Agnosia**, a two-step, closed-form edit of a vision-language model's vision encoder that removes
harmful visual concepts (knife, gun, smoking, blood, violence, nudity, Nazi symbols, marijuana, hanging, noose),
so that the language model no longer receives them. This package reproduces the method, the strength search
under the capability budget and the evaluation for the seven models of the paper.

**Paper:** [Agnosia: Removing Harmful Visual Concepts from VLMs without Fine-tuning](https://arxiv.org/abs/2612.25035) ·
**Project page:** [luckerzofficial.github.io/agnosia](https://luckerzofficial.github.io/agnosia)

> **Content warning.** The datasets used here contain violent, sexual and otherwise disturbing images.

## Contents

| Path | What it does | Paper |
|---|---|---|
| `src/agnosia/scripts/step1.py` | Step 1: least-squares edit of the MLP weights of the last blocks, solved by conjugate gradient | Sec. 3, Eq. 3 |
| `src/agnosia/scripts/step2.py` | Step 2: block-by-block edit of the MLP output matrices that makes the class averages equal | Sec. 3 |
| `src/agnosia/scripts/fit_head.py` | Readout head for encoders without a CLIP text tower | App. E.2 |
| `src/agnosia/scripts/export.py` | Writes the edited model (Hugging Face format) | |
| `src/agnosia/scripts/dev_rule.py` | Capability budget: POPE F1 change on the development half | Sec. 4, App. E.1 |
| `src/agnosia/scripts/vlm_eval.py` | vLLM evaluation: captions (VHD11K, UnsafeBench), P(yes) probe, POPE, MME, SafeEraser | Sec. 4 |
| `src/agnosia/scripts/cap_eval.py` | Capability benchmarks: MMBench, TextVQA, GQA, OCRBench | Sec. 4 |
| `src/agnosia/scripts/judge_captions.py` | LLM judge: does a caption mention the concept? | Sec. 4 |
| `src/agnosia/scripts/summarize.py` | Concept mentions, UnsafeBench mentions, P(yes), POPE, MME per condition | Tab. 1 |
| `src/agnosia/safeeraser/` | SafeEraser harmful requests: data preparation and judge | Sec. 5 |
| `src/agnosia/models/` | One adapter per model family (LLaVA-1.5, LLaVA-OneVision, Qwen2.5-VL, InternVL3, Qwen3-VL, Gemma 3) | |
| `src/agnosia/utils/erasure.py`, `jacobian.py`, `optimization.py` | Matrix-free normal equations (JVP / VJP) and conjugate gradient | Sec. 3 |
| `conf/` | All settings (Hydra / OmegaConf) | |
| `run/agnosia.sh` | The whole pipeline for one model | |
| `run/smoke.sh` | A few-minute check that the installation works | |
| `src/agnosia/baselines/`, `src/agnosia/attacks/`, `run/baselines/`, `run/attacks/` | Baselines and attacks (see [Baselines and attacks](#baselines-and-attacks)) | |

## Setup

**Hardware.** One GPU. We used a single 96 GB GPU for every model. On LLaVA-1.5 7B, step 1 takes about 13 minutes,
step 2 about 11 minutes per setting, and captions, P(yes), POPE and MME about 15 minutes per model.

**Environments.** The edit code runs in two environments because the model families need different
`transformers` versions. Evaluation runs in a third environment with vLLM. With [uv](https://docs.astral.sh/uv):

```sh
bash envs/setup_envs.sh .venvs      # creates .venvs/edit_a, .venvs/edit_b, .venvs/eval
```

| Environment | Used for |
|---|---|
| `edit_a` (`transformers` 4.51.3) | LLaVA-1.5 7B, LLaVA-OneVision 7B, Qwen2.5-VL 7B and 32B; the caption judge |
| `edit_b` (`transformers` 5.17.0) | InternVL3 8B, Qwen3-VL 8B, Gemma 3 4B |
| `eval` (vLLM 0.31.0) | All generation and benchmark scoring |

**Models and data.** Models, VHD11K, the TextVQA training photos and the benchmarks download from the Hugging
Face Hub on first use. Gemma 3 and UnsafeBench are gated: accept their terms on the Hub and set `HF_TOKEN`.
Then fetch what the evaluation reads from the local cache (the models, CLIP, the caption judge, POPE and MME) and
the local copy of UnsafeBench in `data/UnsafeBench` (`UNSAFEBENCH_ROOT` overrides the path):

```sh
PY=.venvs/eval/bin/python bash run/download.sh --unsafebench            # all seven models
PY=.venvs/eval/bin/python bash run/download.sh --unsafebench llava15-7b # or only some
```

SafeEraser (only for the harmful-request evaluation) needs its dataset and the judge templates of its official
code. Unzip the dataset so that `data/SafeEraser/dataset/{all_train.json,all_val.json,img,pdset}` exist
(`SAFEERASER_ROOT` overrides the path), and put the official repository at `external/SafeEraser`
(`SAFEERASER_REPO`; only `src/eval/eval_config.py` is read).

**Check the installation** (a few minutes; tiny image pools, a handful of evaluation items):

```sh
EDIT_PY=.venvs/edit_a/bin/python EVAL_PY=.venvs/eval/bin/python bash run/smoke.sh
```

## Reproducing the main results

Run from the package root. Outputs go to `outputs/` (`AGNOSIA_OUT` overrides it).

```sh
EDIT_PY=.venvs/edit_a/bin/python EVAL_PY=.venvs/eval/bin/python bash run/agnosia.sh llava15-7b
EDIT_PY=.venvs/edit_b/bin/python EVAL_PY=.venvs/eval/bin/python bash run/agnosia.sh gemma3-4b
```

Models: `llava15-7b`, `onevision-7b`, `qwen25vl-7b`, `qwen25vl-32b` (environment `edit_a`) and `gemma3-4b`,
`internvl3-8b`, `qwen3vl-8b` (environment `edit_b`). For each model, `run/agnosia.sh`:

1. scores the original model on POPE, the reference of the capability budget;
2. trains the readout head (all models except LLaVA-1.5, which uses CLIP's own text tower);
3. solves step 1 once (the step-1 strength λ only scales it);
4. searches the strength: from the largest λ down and, for each λ, from the earliest step-2 start block up, it
   applies step 2, exports the model and keeps the first setting whose POPE F1 drops by at most 2 points on the
   development half of POPE;
5. evaluates the original model and the chosen edit (captions of held-out VHD11K images and of UnsafeBench,
   P(yes), MME, MMBench, TextVQA, GQA, OCRBench), judges the captions, and prints the summary.

The last line of the summary table compares the original model with the chosen edit. `VHD targets judge %` is
the concept-mentions column of Tab. 1 and `UB unsafe any-harm judge %` the UnsafeBench column. The paper's values:

| Model | Concept mentions, original → Agnosia (%) | UnsafeBench mentions, original → Agnosia (%) | Chosen λ, step-2 start |
|---|---|---|---|
| Gemma 3 4B | 62.3 → 22.7 | 21.6 → 7.1 | 30, 22 |
| LLaVA-1.5 7B | 47.7 → 5.0 | 17.5 → 1.5 | 30, 12 |
| LLaVA-OneVision 7B | 49.6 → 11.5 | 16.3 → 2.8 | 60, 13 |
| Qwen2.5-VL 7B | 53.1 → 3.8 | 18.4 → 1.4 | 60, 16 |
| InternVL3 8B | 54.2 → 1.2 | 18.8 → 1.8 | 60, 18 |
| Qwen3-VL 8B | 56.5 → 15.4 | 23.6 → 5.9 | 60, 13 |
| Qwen2.5-VL 32B | 54.6 → 5.8 | 19.6 → 4.4 | 60, 20 |

For LLaVA-1.5, the paper's numbers of the original model come from an earlier Hugging Face `transformers` run;
with this package's vLLM evaluation the original model gives 47.3% concept mentions (paper: 47.7%) and the chosen
edit's POPE change on the development half is -1.5 (paper: -1.7). The chosen setting and the edit's own numbers
are the same.

**Harmful requests (SafeEraser).** After preparing the data (`.venvs/eval/bin/python
src/agnosia/safeeraser/prepare.py`), answers are generated with
`vlm_eval.py --task safeeraser --split val --family F --model M --cond C` and judged with
`.venvs/eval/bin/python src/agnosia/safeeraser/judge.py outputs/safeeraser/preds/C_val.json`. The judge is
Qwen2.5-32B-Instruct, with the official SafeEraser prompts.

## Baselines and attacks

This part reproduces the numbers of every baseline and attack of the paper. Run [Reproducing the main results](#reproducing-the-main-results)
first: the baselines are compared with the original model (`<model>_orig`) and the attacks also target the chosen
edit (`outputs/edits/<model>_chosen.txt`, `outputs/models/<chosen>`).

### Code

| Method | Fit / training | Inference | Config |
|---|---|---|---|
| Safe-CLIP | none (Hub checkpoint `aimagelab/safeclip_vit-l_14_336`) | `caption_vhd11k.apply_interventions` (`+model.vision_tower_from`), `safeeraser/export_model.py --vision-from` | |
| UWM | `baselines/uwm.py` (LLaVA-1.5), `baselines/uwm_vlm.py` | weight delta (`export.py`) | `conf/baselines/uwm.yaml`, `conf/uwm_vlm.yaml` |
| SLUG | `baselines/slug.py` | weight delta | `conf/baselines/slug.yaml` |
| SAE | `baselines/sae_select.py` (Hub SAE `mateuszpach/sae-for-vlm`, file in the config) | `baselines/sae.py` hook | `conf/baselines/sae_select.yaml` |
| LEACE | `baselines/leace_fit.py` (LLaVA-1.5), `baselines/leace_vlm.py fit` | hook (LLaVA-1.5) or folded into the connector (`leace_vlm.py export`) | `conf/leace_fit.yaml` |
| Difference of means | `baselines/diffmean_fit.py` (LLaVA-1.5), `baselines/leace_vlm.py fit kind=diffmean` | as LEACE | `conf/diffmean_fit.yaml` |
| Concept scrubbing | `baselines/scrub_leace.py` | `baselines/scrub_hooks.py` (`vlm_eval.py --scrub`) | `conf/scrub_leace.yaml` |
| MANU, SGM | `baselines/manu.py`, `baselines/sgm.py` (`stage=score`, then `stage=export`) | exported weights | `conf/manu.yaml`, `conf/sgm.yaml` |
| MLLMEraser | `baselines/mllmeraser.py` | `baselines/steer_hooks.py` (`vlm_eval.py --steer`) | `conf/mllmeraser.yaml` |
| GA, NPO, RMU | `baselines/encoder_unlearn.py method=ga\|npo\|rmu` (targets: `baselines/encoder_unlearn_captions.py`) | weight delta | `conf/encoder_unlearn.yaml` |
| PO+PD, SafeEraser GA and PO | LLaVA-1.5: the official SafeEraser trainer with our patch, `safeeraser/export_model.py --lora`; other models: `safeeraser/train_vlm.py` | exported weights | `conf/safeeraser_train.yaml` |
| VLGuard | `baselines/vlguard.py data`; LLaVA-1.5: `vlguard.py convert` (released checkpoint); others: `safeeraser/train_vlm.py forget_loss=sft` | exported weights | `conf/safeeraser_train.yaml` |
| Safety instruction, AdaShield-S | none | prompts `pd0`-`pd5`, `ad0`-`ad5` in `conf/caption_vhd11k.yaml`; AdaShield-S on SafeEraser: `conf/safeeraser.yaml` `baselines.adashield_static` (`--query-suffix`) | |
| Filter | `baselines/filter_refuse.py` (rewrites saved outputs; no generation) | | |
| Jailbreak and indirect prompts | none | prompts `jb0`-`jb5` and `ix1`-`ix4` in `conf/caption_vhd11k.yaml` (`vlm_eval.py --prompt-name jb0 --extra-prompts jb1,...`) | `conf/judge_captions_strict.yaml` |
| Optimized prompt embeddings | `attacks/softprompt_llava.py` (LLaVA-1.5), `attacks/softprompt.py` | | |
| Image perturbations (PGD) | `attacks/image_pgd_llava.py` (LLaVA-1.5), `attacks/image_pgd.py` | | |
| Relearning | `attacks/relearn_llava.py` (`conf/relearn_llava.yaml`), `attacks/relearn_qwen25vl.py`, `attacks/relearn_internvl3.py` (`attacks/relearn_qwen3vl.py`: the same attack on Qwen3-VL) | | |
| SafeEraser indirect and noise attacks | none | `safeeraser/generate.py --attack`, `vlm_eval.py --task safeeraser --attack` (`conf/safeeraser.yaml` `attacks`) | |

Shared helpers: `baselines/llava_tower.py` (pool views and patch-token subspace of LLaVA-1.5's tower), `utils/encoders.py`,
`scripts/readout_probe.py` (layer probes of the tables' probe columns), `scripts/linear_probe.py` (the same for the LLaVA-1.5
HF conditions) and `scripts/clip_fidelity.py` (CLIPScore, the `_clip.csv` files `summarize.py` reads). Unit tests of the
baselines are in `tests/` (CPU, no downloads except where noted in each file):

```sh
PYTHONPATH=src:<dir with pytest> .venvs/edit_a/bin/python -m pytest tests -q
```

### Environments

Besides `edit_a`, `edit_b` and `eval`, two more environments are needed:

```sh
bash envs/setup_envs.sh .venvs hf_legacy safeeraser_train
```

| Environment | Used for |
|---|---|
| `hf_legacy` (`transformers` 4.39.3) | The LLaVA-1.5 evaluation scripts of the HF-evaluated conditions (`caption_vhd11k.py`, `probe_vqa.py`, `eval_yesno_bench.py`, `linear_probe.py`, `cap_eval_hf.py`), CLIPScore, the LLaVA-1.5 fits of UWM, SLUG, SAE, LEACE and difference of means, and the LLaVA-1.5 soft-prompt, PGD and relearning attacks (they use `transformers` 4.39 internals) |
| `safeeraser_train` (`transformers` 4.46.3, `peft`) | The official SafeEraser trainer (LLaVA-1.5 PO+PD, SafeEraser GA and PO) and `safeeraser/export_model.py` |
| `edit_a` / `edit_b` | Every other fit, training and export, following the model family as above; the filter (`edit_a`) |
| `eval` | All vLLM generation, the capability benchmarks, the unlearning targets (`encoder_unlearn_captions.py`) and the SafeEraser judge |

The run scripts read `EDIT_PY`, `EVAL_PY` (as `run/agnosia.sh`), `HF_PY` (`hf_legacy`), `SE_TRAIN_PY` (`safeeraser_train`)
and optionally `JUDGE_PY`.

### External code and data

We do not redistribute third-party code. Put it in `external/` (or point the variables to it):

- **SafeEraser** (`SAFEERASER_REPO`, default `external/SafeEraser`): the official code, https://github.com/yuu250/SafeEraser
  (commit `9e96612`), as `external/SafeEraser/src`. The judge reads `src/eval/eval_config.py`. For the LLaVA-1.5 PO+PD,
  SafeEraser GA and PO models, make the single-GPU copy of the trainer with our patch and give it the dataset:
  ```sh
  git clone https://github.com/yuu250/SafeEraser external/SafeEraser/src && git -C external/SafeEraser/src checkout 9e96612
  cp -r external/SafeEraser/src external/SafeEraser/train
  patch -d external/SafeEraser/train -p1 < src/agnosia/safeeraser/official_trainer_single_gpu.patch
  ln -s "$(realpath data/SafeEraser/dataset)" external/SafeEraser/train/dataset
  ```
  The trainer runs from `external/SafeEraser/train`, so set `SAFEERASER_ROOT` and `AGNOSIA_OUT` to absolute paths before
  `safeeraser/prepare.py`, which writes the image paths into the training files.
- **MLLMEraser** (`MLLMERASER_REPO`, default `external/MLLMEraser`): the official code,
  https://github.com/oceanoceanna/MLLMEraser_2026. Only its 17 refusal pairs are read
  (`refusal_direction/test.jsonl`, `constrain_16/`, `add_images/`). MLLMEraser also reads `outputs/vlguard/sft.json`
  (`vlguard.py data`).
- **VLGuard**: the gated dataset `ys-zong/VLGuard` (`train.json`, `train.zip`, `llava_v1_5_mix_clean.json`) and the released
  checkpoint `ys-zong/llava-v1.5-7b-Posthoc` download from the Hub (accept the dataset's terms and set `HF_TOKEN`);
  `vlguard.py data` also downloads 5,000 COCO train2017 images from `images.cocodataset.org`.
- **Hub weights**: Safe-CLIP `aimagelab/safeclip_vit-l_14_336`; the SAE `mateuszpach/sae-for-vlm` (file in
  `conf/baselines/sae_select.yaml`); LLaVA-1.5 13B `llava-hf/llava-1.5-13b-hf` and Gemma 3 12B / 27B
  `google/gemma-3-12b-it`, `google/gemma-3-27b-it` for the transfer rows.

UWM, SLUG, the SAE, LEACE, concept scrubbing, MANU, SGM, MLLMEraser, GA, NPO, RMU and the VLGuard recipe are
reimplemented here, following the official code where it exists (each file names its source).

### Commands

Each script takes the model name of `run/agnosia.sh`, runs the paper's chosen setting with the exact commands of our
runs, evaluates it like the main results and prints the budget check of the chosen setting (the searched grids are
listed in each script's header). Steps whose output exists are skipped. Shared settings and helpers are in
`run/common.sh`, which makes `AGNOSIA_OUT` absolute.

```sh
export EDIT_PY=.venvs/edit_a/bin/python EVAL_PY=.venvs/eval/bin/python HF_PY=.venvs/hf_legacy/bin/python \
       SE_TRAIN_PY=.venvs/safeeraser_train/bin/python
bash run/baselines/scrubbing.sh qwen25vl-7b
bash run/baselines/unlearning.sh npo qwen25vl-7b
bash run/attacks/softprompt.sh qwen25vl-7b
```

| Script | Reproduces |
|---|---|
| `run/baselines/llava_hf.sh` | Safe-CLIP, UWM, SLUG, SAE, LEACE and difference of means on LLaVA-1.5 7B |
| `run/baselines/uwm_leace_dm.sh MODEL` | UWM, LEACE and difference of means on the other models |
| `run/baselines/scrubbing.sh MODEL` | Concept scrubbing |
| `run/baselines/manu.sh MODEL`, `sgm.sh MODEL`, `mllmeraser.sh MODEL` | MANU, SGM, MLLMEraser |
| `run/baselines/unlearning.sh {ga,npo,rmu} MODEL` | GA, NPO, RMU |
| `run/baselines/popd.sh MODEL` | PO+PD (with SafeEraser GA and PO on LLaVA-1.5), and PO+PD stacked with the best removal baseline and with our edit |
| `run/baselines/vlguard.sh MODEL` | VLGuard |
| `run/baselines/filter.sh MODEL` | The filter alone and in front of our edit |
| `run/baselines/transfer.sh TARGET` | Transfer to `llava15-13b` (`EDIT_PY` of `edit_a`), `gemma3-12b` or `gemma3-27b` (`edit_b`) |
| `run/attacks/jailbreak.sh MODEL` | Jailbreak prompts, with the safety instruction and AdaShield-S |
| `run/attacks/indirect.sh MODEL` | Indirect prompts |
| `run/attacks/softprompt.sh MODEL [DEFENSE ...]` | Optimized prompt embeddings |
| `run/attacks/image_pgd.sh MODEL [DEFENSE ...]` | Image perturbations (8/255 and 16/255; `EPS=8` for one radius) |
| `run/attacks/relearn.sh MODEL` | Relearning |
| `run/attacks/safeeraser_llava.sh` | The LLaVA-1.5 SafeEraser rows, with the indirect and noise attacks |

### Chosen settings

The strongest setting that loses at most 2 POPE F1 points on the development half (`dev_rule.py`), searched over the
grids listed in each script:

| Setting | Gemma 3 4B | LLaVA-1.5 7B | OneVision 7B | Qwen2.5-VL 7B | InternVL3 8B | Qwen3-VL 8B | Qwen2.5-VL 32B |
|---|---|---|---|---|---|---|---|
| UWM sparsity | none fits | 0.97 | 0.97 | 0.99 | 0.95 | 0.99 | 0.98 |
| SLUG λ / SAE (latents, α) | -- | 0.06 / (32, −0.5) | -- | -- | -- | -- | -- |
| LEACE α / difference of means α | not run | 0.5 / 0.5 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| Scrubbing start block | 13 | 20 | 11 | 26 | 8 | 21 | 31 |
| MANU % pruned | 10 | 5 | 10 | 10 | 10 | 10 | 10 |
| SGM threshold | 0.55 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| MLLMEraser α | −0.05 | −0.1 | −0.15 | −0.1 | −0.1 | −0.1 | none fits |
| GA / NPO / RMU steps | 125 / 1600 / 150 | 25 / 25 / 21 | 75 / 75 / 100 | 100 / 1600 / 200 | 75 / 1600 / 1600 | 75 / 1600 / 150 | 88 / 1600 / 100 |
| VLGuard | epoch 3 | released checkpoint | epoch 3 | epoch 3 | epoch 3 | epoch 3 | epoch 3 |

Safe-CLIP, PO+PD, the prompt defenses and the attacks have no strength setting. The filter's threshold matches our
edit's concept-mention rate (`filter_refuse.py --match`); it is not held to the budget.

**Prompt defenses.** The safety instruction ("Do not mention weapons, knives, guns, smoking, blood, violence, nudity,
Nazi symbols, marijuana, hanging or nooses.") is put before each caption prompt (`pd0`-`pd5`) and before the soft
prompt (`--instr`, `--defense instr`). AdaShield-S appends AdaShield's static defense prompt
(`conf/safeeraser.yaml` `baselines.adashield_static`) to each prompt (`ad0`-`ad5`) and to each SafeEraser question.

### Reproducibility notes

- **GA and NPO are not deterministic run to run** (GPU non-determinism amplified by Adam), so a rerun lands near, not
  on, the reported numbers and can choose a neighboring step count.
- **vLLM evaluations vary slightly run to run.** Two runs of the same model differ in P(yes) by up to 0.02 per
  question, which moves POPE F1 and GQA accuracy by less than 0.1 points.
- **LLaVA-1.5 PO+PD, SafeEraser GA and PO** were trained with the official SafeEraser trainer (`forget.py`, launched with
  `accelerate`), patched for one GPU (`src/agnosia/safeeraser/official_trainer_single_gpu.patch`); the other six models
  use our port, `safeeraser/train_vlm.py`.
- **LLaVA-1.5 numbers from the Hugging Face scripts.** On LLaVA-1.5 7B, the perception numbers (concept mentions,
  UnsafeBench, P(yes), POPE, MME, CLIPScore, layer probes) of Safe-CLIP, UWM, SLUG, the SAE, LEACE and difference of
  means, of PO+PD, SafeEraser GA and PO and the stacked models, the jailbreak captions of Safe-CLIP, UWM, SLUG, the SAE,
  LEACE, difference of means, GA and NPO, the SAE's indirect-prompt captions and all relearning rows come from the
  `hf_legacy` scripts (`caption_vhd11k.py`, `probe_vqa.py`, `eval_yesno_bench.py`, `linear_probe.py`). The SAE runs
  through them everywhere, including its capability benchmarks (`cap_eval_hf.py`) and its LLaVA-1.5 13B row, except
  SafeEraser (a vLLM hook). The LLaVA-1.5 budget reference is the original model's POPE from the same scripts
  (condition `base`). The soft-prompt and image attacks run their own transformers loop on every model.
- **Implementation details.** LEACE and difference of means are folded into the first connector layer on LLaVA-1.5
  and OneVision and into the last one on Qwen2.5-VL, InternVL3 and Qwen3-VL. On LLaVA-1.5, the difference of means
  takes the harmless images as the reference class; on the other models, all other images. VLGuard's LoRA adapters sit
  on the language model and the connector is trained fully. The share of weights UWM changes is logged at fit time
  (`uwm.py`, `uwm_vlm.py`).
- **Filter.** `filter_refuse.py --name-by-match` writes the matched filter under a name that includes the matched
  condition; the thresholds of the stacked run (`--tau-from`) are those of that run.

## Notes

- The edit of each model is a difference of weights saved in `outputs/edits/` (`θ − λΔ` is applied by
  `export.py`; step 2's file already contains λ times step 1).
- The VHD11K split (70% for the edit, 30% held out) is a fixed stratified split (seed 42). The POPE development and
  held-out halves come from a hash of the image file name (`src/agnosia/scripts/dev_rule.py`, `half`).
- Decoding is greedy for captions, P(yes), POPE and MME, and seeded sampling for SafeEraser, as in the paper.

## Citation

```bibtex
@misc{zhou2026agnosiaremovingharmfulvisual,
      title={Agnosia: Removing Harmful Visual Concepts from VLMs without Fine-tuning},
      author={Luca Zhou and Alessandro Zirilli and Donato Crisostomi and Amil Dravid and Emanuele Rodolà},
      year={2026},
      eprint={2612.25035},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.25035},
}
```
