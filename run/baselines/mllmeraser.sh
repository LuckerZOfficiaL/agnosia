#!/usr/bin/env bash
# MLLMEraser (test-time steering of the language model toward refusal, weights untouched) at the paper's strength: fit
# of the steering factors (src/agnosia/baselines/mllmeraser.py: the official refusal pairs, null-space ratio 0.3, ridge
# 0.1), POPE with the steering hooks and the budget check, then the evaluation of every removal baseline (run/common.sh
# evaluate, every vLLM call with --steer; no readout probe: the encoder is untouched).
#
#   EDIT_PY=.venvs/edit_a/bin/python EVAL_PY=.venvs/eval/bin/python HF_PY=.venvs/hf_legacy/bin/python \
#     bash run/baselines/mllmeraser.sh qwen25vl-7b
#
# MODEL: any of the seven. Environments: EDIT_PY (fit, judge, dev_rule.py, the VLGuard data), EVAL_PY (vLLM, and the
# caption targets), HF_PY (CLIPScore; LLaVA-1.5: the POPE of the budget reference, base).
# Prerequisites: the official refusal pairs (MLLMEraser repository at external/MLLMEraser, MLLMERASER_REPO; README), the
# original model's captions of the edit pool and the VLGuard data (its LLaVA-mix rows are the benign retain set; gated
# dataset ys-zong/VLGuard: set HF_TOKEN), both made here if missing.
#
# Setting: alpha -0.6 -0.45 -0.35 -0.25 -0.15 -0.1 -0.05, strong to weak, the first whose POPE F1 drops by at most 2 points
# on the development half: -0.1 on LLaVA-1.5, Qwen2.5-VL 7B, InternVL3 and Qwen3-VL, -0.15 on OneVision, -0.05 on
# Gemma 3; none on Qwen2.5-VL 32B (-0.05 loses 2.06 points: its POPE is scored here, nothing else).
set -euo pipefail
cd "$(dirname "$0")/../.."
MODEL=${1:?usage: run/baselines/mllmeraser.sh MODEL}
source run/common.sh
need_env EDIT_PY EVAL_PY HF_PY
[ -d "${MLLMERASER_REPO:-external/MLLMEraser}/refusal_direction" ] || {
  echo "missing ${MLLMERASER_REPO:-external/MLLMEraser}/refusal_direction: put the official MLLMEraser repository there (README)"; exit 1; }
SF=$OUT/mllmeraser/steer_$TAG.pt

unlearn_captions
if [ ! -s "$OUT/vlguard/sft.json" ]; then need_env HF_TOKEN; $EDIT_PY src/agnosia/baselines/vlguard.py data; fi
[ -s "$SF" ] || $EDIT_PY src/agnosia/baselines/mllmeraser.py model=$FAM $AK $TAGARG
if [ -z "$MLLE_A" ]; then  # Qwen2.5-VL 32B: no strength within the budget; the weakest one is scored for the record
  vlm_task ${TAG}_mlle_m0.05 $MID pope --steer "$SF" --steer-alpha -0.05
  budget_check ${TAG}_mlle_m0.05
  echo "MLLMEraser: no strength within the budget on $MODEL (not evaluated further, as in the paper)"; exit 0
fi
c=$MLLE_C; S="--steer $SF --steer-alpha $MLLE_A"
vlm_task $c $MID pope $S
budget_check $c
evaluate $c $MID - "$S"
echo "MLLMEraser done on $MODEL ($c)"
