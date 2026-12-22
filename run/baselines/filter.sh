#!/usr/bin/env bash
# Filter-and-refuse (src/agnosia/baselines/filter_refuse.py): a zero-shot CLIP image filter in front of the original
# model, which refuses every flagged image; it generates nothing and rewrites saved outputs (captions, P(yes), POPE, MME,
# SafeEraser answers). Two columns of the filter table:
#   Filter          the filter in front of the original model, its threshold matched to our edit's concept-mention rate
#                   (condition flt_[<ref>_]clipzs_match_<ours>; <ref> omitted for LLaVA-1.5, whose reference is base)
#   Filter + ours   the same threshold in front of our edit (condition flt_<ours>_clipzs_match)
# then the SafeEraser judge on the rewritten answers.
#
#   EDIT_PY=.venvs/edit_a/bin/python EVAL_PY=.venvs/eval/bin/python HF_PY=.venvs/hf_legacy/bin/python \
#     bash run/baselines/filter.sh qwen25vl-7b
#
# MODEL: llava15-7b | onevision-7b | qwen25vl-7b | internvl3-8b | qwen3vl-8b | gemma3-4b (not in the table: Qwen2.5-VL 32B).
# Environments: EDIT_PY (filter_refuse.py, judge), EVAL_PY (vLLM, SafeEraser), HF_PY (CLIPScore; the Hugging Face
# captions of the LLaVA-1.5 original, base, whose clean images every model's CLIPScore column uses).
# Prerequisites: our chosen edit (run/agnosia.sh); the outputs of the original model and of our edit are completed here
# when missing (captions with judge and CLIPScore, P(yes), POPE, MME, SafeEraser val answers). The original model is
# base on LLaVA-1.5 (Hugging Face pipeline; SafeEraser answers: vanilla, generate.py) and <model>_orig elsewhere.
# Setting: no budget; the threshold is the one whose VHD11K mention rate on the original model's captions is closest
# to our edit's (801 quantiles of the filter score on the evaluation images).
set -euo pipefail
cd "$(dirname "$0")/../.."
MODEL=${1:?usage: run/baselines/filter.sh MODEL}
source run/common.sh
[ "$MODEL" != qwen25vl-32b ] || { echo "the filter table has no Qwen2.5-VL 32B column"; exit 1; }
need_env EDIT_PY EVAL_PY HF_PY
ours

# 1. Inputs: the original model and our edit
cond_eval base llava-hf/llava-1.5-7b-hf "" vhd   # clean images of the CLIPScore columns
if [ "$MODEL" = llava15-7b ]; then
  R=base; SR=vanilla
  base_reference
  se_gen vanilla llava-hf/llava-1.5-7b-hf
else
  R=$ORIG; SR=$ORIG
  for t in vhd unsafebench probe pope mme; do vlm_task $R $MID $t; done
  vhd_score $R
  ub_score $R
  se_vlm $R $MID
fi
for t in vhd unsafebench probe pope mme; do vlm_task $OURS "$OURS_M" $t; done
vhd_score $OURS
ub_score $OURS
se_vlm $OURS "$OURS_M"

# 2. Filter alone, matched to our edit's mention rate (also writes the development-rule point, not reported)
TAGR=""; PRE=""; [ $R = base ] || { TAGR=_$R; PRE=${R}_; }
[ -s "$OUT/filter/matched_$OURS/filter_clipzs$TAGR.json" ] || $EDIT_PY src/agnosia/baselines/filter_refuse.py --ref $R \
    --match $OURS --se-ref $SR --out-dir filter/matched_$OURS --name-by-match

# 3. The same filter in front of our edit
[ -s "$OUT/filter/filter_clipzs_$OURS.json" ] || $EDIT_PY src/agnosia/baselines/filter_refuse.py --ref $OURS --match $OURS \
    --se-ref $OURS --tau-from filter/matched_$OURS --tau-ref $R

# 4. SafeEraser judge of the rewritten answers
se_judge "$SE/preds/flt_${PRE}clipzs_match_${OURS}_val.json" "$SE/preds/flt_${OURS}_clipzs_match_val.json"
echo "filter done on $MODEL"
