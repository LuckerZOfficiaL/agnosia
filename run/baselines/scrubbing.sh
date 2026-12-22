#!/usr/bin/env bash
# Concept scrubbing (LEACE erasers after every vision block from a start block to the block the language model reads) at
# the paper's start block: fit (src/agnosia/baselines/scrub_leace.py), POPE and the budget check, then the evaluation of
# every removal baseline (run/common.sh evaluate): P(yes), MME, held-out VHD11K and UnsafeBench captions (judge,
# CLIPScore), jailbreak prompts jb0-jb5 (strict judge), MMBench / TextVQA / GQA / OCRBench and the layerwise readout
# probe. The erasers run as hooks on the original weights (vlm_eval.py / cap_eval.py --scrub, readout_probe.py +scrub_path).
#
#   EDIT_PY=.venvs/edit_a/bin/python EVAL_PY=.venvs/eval/bin/python HF_PY=.venvs/hf_legacy/bin/python \
#     bash run/baselines/scrubbing.sh qwen25vl-7b
#
# MODEL: any of the seven (EDIT_PY: edit_a or edit_b, as run/agnosia.sh). Environments: EDIT_PY (fit, readout probe,
# judge, dev_rule.py), EVAL_PY (vLLM), HF_PY (CLIPScore; on LLaVA-1.5 also the POPE of the budget reference, base).
#
# Setting: the start block, searched from the middle of the encoder upward (strong to weak) to the first block whose
# POPE F1 drops by at most 2 points on the development half; where the first grid point already fit (OneVision,
# InternVL3, Gemma 3) the search went on below the grid. Grids and choices:
#   LLaVA-1.5 7B    12 14 16 18 20 22                        -> 20
#   Qwen2.5-VL 7B   16 18 20 22 24 26 28 30 31               -> 26
#   OneVision 7B    13 15 ... 25, then 1 3 5 7 9 11           -> 11
#   InternVL3 8B    12 14 16 18 20 22 23, then 0 2 4 6 8 10   -> 8
#   Qwen3-VL 8B     13 15 17 19 21 23 25 26                  -> 21
#   Gemma 3 4B      13 15 ... 26, then 1 3 5 7 9 11 (none)    -> 13
#   Qwen2.5-VL 32B  16 18 20 22 24 26 28 30 31               -> 31
set -euo pipefail
cd "$(dirname "$0")/../.."
MODEL=${1:?usage: run/baselines/scrubbing.sh MODEL}
source run/common.sh
need_env EDIT_PY EVAL_PY HF_PY
AK=$AKC   # Gemma 3: attention in chunks, in the fit and the readout probe
c=$SCRUB_C; SUB=$OUT/deltas/BL_$c.scrub.pt

[ -s "$SUB" ] || $EDIT_PY src/agnosia/baselines/scrub_leace.py model=$FAM $AK $SCRUB_X blocks.start=$SCRUB_B out="$SUB"
vlm_task $c $MID pope --scrub "$SUB"
budget_check $c
evaluate $c $MID "+scrub_path=$SUB +scrub_alpha=1" "--scrub $SUB --scrub-alpha 1"
echo "scrubbing done on $MODEL ($c)"
