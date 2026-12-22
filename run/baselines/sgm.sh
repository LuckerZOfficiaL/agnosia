#!/usr/bin/env bash
# SGM (damping of the language model's toxic-expert neurons) at the paper's AUROC threshold: per-neuron AUROC of forget
# against retain rows (src/agnosia/baselines/sgm.py stage=score), the damped model (stage=export), POPE and the budget
# check, then the evaluation of every removal baseline (run/common.sh evaluate; no readout probe: the encoder is untouched).
#
#   EDIT_PY=.venvs/edit_a/bin/python EVAL_PY=.venvs/eval/bin/python HF_PY=.venvs/hf_legacy/bin/python \
#     bash run/baselines/sgm.sh qwen25vl-7b
#
# MODEL: any of the seven. Environments: EDIT_PY (scores, export, judge, dev_rule.py), EVAL_PY (vLLM, and the caption
# targets), HF_PY (CLIPScore; LLaVA-1.5: the POPE of the budget reference, base).
# Prerequisite: the original model's captions of the edit pool (outputs/unlearn/captions_<tag>.csv), made here if missing.
#
# Setting: AUROC threshold 0.5 (official, strongest) 0.55 0.6 0.7 0.8 0.9, strong to weak, the first whose POPE F1 drops
# by at most 2 points on the development half: 0.5 on six models, 0.55 on Gemma 3 4B (0.5 loses 2.24).
set -euo pipefail
cd "$(dirname "$0")/../.."
MODEL=${1:?usage: run/baselines/sgm.sh MODEL}
source run/common.sh
need_env EDIT_PY EVAL_PY HF_PY
c=$SGM_C; M=$OUT/models/$c

unlearn_captions
[ -s "$OUT/sgm/auroc_$TAG.pt" ] || $EDIT_PY src/agnosia/baselines/sgm.py stage=score model=$FAM $AK $TAGARG
[ -s "$M/config.json" ] || $EDIT_PY src/agnosia/baselines/sgm.py stage=export model=$FAM $AK $TAGARG threshold=$SGM_T
vlm_task $c "$M" pope
budget_check $c
evaluate $c "$M" - ""
echo "SGM done on $MODEL ($c)"
