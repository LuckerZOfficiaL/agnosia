#!/usr/bin/env bash
# MANU (modality-aware neuron pruning) at the paper's share of pruned channels: activation scores on the edit pool with
# the original model's captions (src/agnosia/baselines/manu.py stage=score), the pruned model (stage=export: the last 3
# vision blocks the language model reads and the last 3 language-model layers), POPE and the budget check, then the
# evaluation of every removal baseline (run/common.sh evaluate), including the readout probe on its vision part.
#
#   EDIT_PY=.venvs/edit_a/bin/python EVAL_PY=.venvs/eval/bin/python HF_PY=.venvs/hf_legacy/bin/python \
#     bash run/baselines/manu.sh qwen25vl-7b
#
# MODEL: any of the seven. Environments: EDIT_PY (scores, export, readout probe, judge, dev_rule.py), EVAL_PY (vLLM,
# and the caption targets), HF_PY (CLIPScore; LLaVA-1.5: the POPE of the budget reference, base).
# Prerequisite: the original model's captions of the edit pool (outputs/unlearn/captions_<tag>.csv), made here if missing.
#
# Setting: share of channels pruned in each group, 10 5 2 1 0.5 0.2 0.1 (%), strong to weak, the first whose POPE F1
# drops by at most 2 points on the development half: 5% on LLaVA-1.5 (10% loses 2.4), 10% on the other six.
set -euo pipefail
cd "$(dirname "$0")/../.."
MODEL=${1:?usage: run/baselines/manu.sh MODEL}
source run/common.sh
need_env EDIT_PY EVAL_PY HF_PY
c=$MANU_C; M=$OUT/models/$c

unlearn_captions
[ -s "$OUT/manu/scores_$TAG.pt" ] || $EDIT_PY src/agnosia/baselines/manu.py stage=score model=$FAM $AK $TAGARG
[ -s "$M/config.json" ] || $EDIT_PY src/agnosia/baselines/manu.py stage=export model=$FAM $AK $TAGARG percent=$MANU_P
vlm_task $c "$M" pope
budget_check $c
evaluate $c "$M" "+delta_path=$OUT/deltas/BL_$c.pt +scale_lambda=1" ""
echo "MANU done on $MODEL ($c)"
