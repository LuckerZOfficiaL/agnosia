#!/usr/bin/env bash
# Transfer of the baselines to larger models of the same family, unchanged and at the small model's chosen setting (the
# transfer table): the original larger model, then
#   llava15-13b  Safe-CLIP, UWM, SLUG, LEACE, difference of means (src/agnosia/baselines/transfer_llava13b.py: the 13B
#                vision tower is the 7B one, so the 7B artifacts apply as they are; vLLM evaluation), the SAE clamp (an
#                inference-time hook: Hugging Face scripts), GA and NPO (the LLaVA-1.5 7B deltas)
#   gemma3-12b, gemma3-27b  GA and NPO (the Gemma 3 4B deltas: the family uses one vision tower)
# each with P(yes), POPE, MME, held-out VHD11K and UnsafeBench captions, judge and CLIPScore.
#
#   EDIT_PY=.venvs/edit_a/bin/python EVAL_PY=.venvs/eval/bin/python HF_PY=.venvs/hf_legacy/bin/python \
#     bash run/baselines/transfer.sh llava15-13b
#   EDIT_PY=.venvs/edit_b/bin/python EVAL_PY=.venvs/eval/bin/python HF_PY=.venvs/hf_legacy/bin/python \
#     bash run/baselines/transfer.sh gemma3-12b
#
# TARGET: llava15-13b (EDIT_PY: edit_a) | gemma3-12b | gemma3-27b (edit_b). Environments: EDIT_PY (exports, judge),
# EVAL_PY (vLLM), HF_PY (CLIPScore; the SAE on LLaVA-1.5 13B).
# Prerequisites: the small model's artifacts (run/baselines/llava_hf.sh, run/baselines/unlearning.sh ga|npo llava15-7b;
# run/baselines/unlearning.sh ga|npo gemma3-4b). No strength is tuned on the larger models.
set -euo pipefail
cd "$(dirname "$0")/../.."
TARGET=${1:?usage: run/baselines/transfer.sh llava15-13b|gemma3-12b|gemma3-27b}
case $TARGET in
  llava15-13b) MODEL=llava15-7b ;;
  gemma3-12b|gemma3-27b) MODEL=gemma3-4b ;;
  *) echo "TARGET: llava15-13b | gemma3-12b | gemma3-27b"; exit 1 ;;
esac
source run/common.sh   # the small model's variables (its GA / NPO choices)
need_env EDIT_PY EVAL_PY HF_PY
case $TARGET in
  llava15-13b) XMID=llava-hf/llava-1.5-13b-hf; X=l13; VO=""; VT="" ;;
  gemma3-12b)  XMID=google/gemma-3-12b-it; X=g12; VO=""; VT="--gpu-memory-utilization 0.45" ;;
  gemma3-27b)  XMID=google/gemma-3-27b-it; X=g27; VO="--gpu-memory-utilization 0.85"; VT=$VO ;;
esac

perception() {  # perception COND MODEL: the vLLM tasks of the transfer table, judge and CLIPScore
  local c=$1 m=$2 t
  for t in probe pope mme vhd unsafebench; do vlm_task $c "$m" $t; done
  clip_score "$OUT/captions/BR_${c}__vhd.csv" "$OUT/captions/BR_${c}__ub.csv"
  judge_files default "$OUT/captions/BR_${c}__vhd.csv" "$OUT/captions/BR_${c}__ub.csv"
}

# 1. The original larger model
V=$VO; perception ${TARGET}_orig $XMID

# 2. LLaVA-1.5 13B: removal baselines
if [ $TARGET = llava15-13b ]; then
  for f in BL_uwm_s0970.pt BL_slug_vhd10.pt BL_leace.subspace.pt BL_diffmean.subspace.pt; do
    need_file "$OUT/deltas/$f" "run run/baselines/llava_hf.sh first"
  done
  CONDS="l13_safeclip l13_uwm_s0970 l13_slug_l0.06 l13_leace_a0.5 l13_diffmean_a0.5"
  done_all=1; for c in $CONDS; do [ -s "$OUT/models/$c/config.json" ] || done_all=0; done
  [ $done_all = 1 ] || $EDIT_PY src/agnosia/baselines/transfer_llava13b.py
  for c in $CONDS; do perception $c "$OUT/models/$c"; done
  # the SAE clamp: Hugging Face scripts, the 7B latent selection
  cond_eval l13_sae $XMID "$SAEARGS" vhd pope mme probe ub
  vhd_score l13_sae
  ub_score l13_sae
fi

# 3. GA and NPO: the small model's deltas on the larger model's vision tower
V=$VT
for c in $GA_C $NPO_C; do
  m=${c#"${TAG}"_}; m=${m%_s*}; xc=${X}_${m}_tx   # e.g. l13_ga_tx
  need_file "$OUT/deltas/BL_$c.pt" "run run/baselines/unlearning.sh $m $MODEL first"
  [ -s "$OUT/models/$xc/config.json" ] || $EDIT_PY src/agnosia/scripts/export.py $FAM "$OUT/deltas/BL_$c.pt" 1 "$OUT/models/$xc" $XMID
  perception $xc "$OUT/models/$xc"
done
echo "transfer done on $TARGET"
