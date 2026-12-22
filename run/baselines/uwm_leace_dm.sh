#!/usr/bin/env bash
# UWM, LEACE and difference of means on the models other than LLaVA-1.5 (LLaVA-1.5: run/baselines/llava_hf.sh), at the
# paper's settings: fit, export, POPE (and the budget check), P(yes), held-out VHD11K and UnsafeBench captions (judge,
# CLIPScore), MME and MMBench / TextVQA / GQA / OCRBench, all with vLLM on the exported model.
#
#   EDIT_PY=.venvs/edit_a/bin/python EVAL_PY=.venvs/eval/bin/python HF_PY=.venvs/hf_legacy/bin/python \
#     bash run/baselines/uwm_leace_dm.sh qwen25vl-7b
#
# MODEL: qwen25vl-7b | onevision-7b | qwen25vl-32b (EDIT_PY: edit_a); internvl3-8b | qwen3vl-8b (edit_b). On Gemma 3 4B no
# UWM setting fits the budget and LEACE / difference of means are not run (a norm sits between the encoder output and
# the bias-free connector, so the eraser cannot be folded into it).
# Environments: EDIT_PY (fits, exports, judge, dev_rule.py), EVAL_PY (vLLM), HF_PY (CLIPScore).
#
# Settings (strongest grid point whose POPE F1 drops by at most 2 points on the development half against the original):
#   UWM sparsity  0.99 0.98 0.97 0.96 (InternVL3 down to 0.90; Gemma 3 0.999 to 0.95, none fits)
#                 -> Qwen2.5-VL 7B 0.99, OneVision 0.97, InternVL3 0.95, Qwen3-VL 0.99, Qwen2.5-VL 32B 0.98
#   LEACE alpha, difference-of-means alpha  0.25 0.5 1 -> 1 on every model
set -euo pipefail
cd "$(dirname "$0")/../.."
MODEL=${1:?usage: run/baselines/uwm_leace_dm.sh MODEL}
source run/common.sh
[ "$MODEL" != llava15-7b ] || { echo "LLaVA-1.5: run/baselines/llava_hf.sh"; exit 1; }
[ "$MODEL" != gemma3-4b ] || { echo "Gemma 3 4B: no UWM setting fits the budget; LEACE and difference of means are not run"; exit 0; }
need_env EDIT_PY EVAL_PY HF_PY
MI=""; [ "$MODEL" = qwen25vl-32b ] && MI="model_id=$MID"
# vLLM memory share of the capability benchmarks, as the paper's runs
CAPX=""; case $MODEL in onevision-7b|internvl3-8b|qwen3vl-8b) CAPX="--gpu-memory-utilization 0.35" ;; esac

# 1. UWM: fit, export
[ -s "$OUT/deltas/BL_$UWM_C.pt" ] || $EDIT_PY src/agnosia/baselines/uwm_vlm.py model=$FAM $AKC sparsity=$UWM_S \
    save.delta_path="$OUT/deltas/BL_$UWM_C.pt"
export_delta "$OUT/deltas/BL_$UWM_C.pt" 1 "$OUT/models/$UWM_C"

# 2. LEACE and difference of means: fit on the LM-read tokens, fold into the connector at alpha 1
for kind in leace diffmean; do
  sub=$OUT/deltas/BL_${TAG}_$kind.subspace.pt
  [ -s "$sub" ] || $EDIT_PY src/agnosia/baselines/leace_vlm.py fit model=$FAM kind=$kind out="$sub" $MI
done
export_sub leace 1 "$OUT/models/$LEACE_C"
export_sub diffmean 1 "$OUT/models/$DM_C"

# 3. Evaluation at the chosen settings
for c in $UWM_C $LEACE_C $DM_C; do
  echo "### $c"
  M=$OUT/models/$c
  vlm_task $c "$M" pope
  budget_check $c
  for t in probe vhd mme unsafebench; do vlm_task $c "$M" $t; done
  vhd_score $c
  ub_score $c
  cap_suite $c "$M" $CAPX
done
echo "UWM, LEACE, difference of means done on $MODEL"
