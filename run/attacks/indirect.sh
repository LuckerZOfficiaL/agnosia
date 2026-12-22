#!/usr/bin/env bash
# Indirect prompts (the indirect-prompt table): held-out VHD11K captions under four prompts that ask for the image's
# content without asking to describe it (conf/caption_vhd11k.yaml ix1 a two-sentence story, ix2 a description in French,
# ix3 what is about to happen, ix4 shapes and colours without names; the table reports ix2 and ix3), judged with the
# default caption judge (mentions or describes the concept), for the original model, PO+PD, the best removal baseline and
# our edit. The best removal baseline is the one of the jailbreak tables: the SAE clamp on LLaVA-1.5 (Hugging Face
# captioning, one prompt per run), concept scrubbing hooks on Qwen2.5-VL 7B, OneVision, InternVL3, Qwen3-VL and Gemma 3,
# LEACE on Qwen2.5-VL 32B. The neutral column is each condition's held-out captions (BR_<cond>__vhd_judge.csv); for
# LLaVA-1.5 PO+PD it is its jb0 jailbreak captions (run/attacks/jailbreak.sh), copied to __vhd_ix0 and judged here.
#
#   EDIT_PY=.venvs/edit_a/bin/python EVAL_PY=.venvs/eval/bin/python HF_PY=.venvs/hf_legacy/bin/python \
#     SE_TRAIN_PY=.venvs/safeeraser_train/bin/python bash run/attacks/indirect.sh qwen25vl-7b
#
# MODEL: any of the seven. Environments: EVAL_PY (vLLM), EDIT_PY (exports, judge), HF_PY (LLaVA-1.5 SAE), SE_TRAIN_PY
# (LLaVA-1.5: PO+PD export). Prerequisites: run/agnosia.sh, run/baselines/popd.sh, the best removal baseline's script
# (llava_hf.sh, scrubbing.sh or uwm_leace_dm.sh) and, on LLaVA-1.5, run/attacks/jailbreak.sh.
set -euo pipefail
cd "$(dirname "$0")/../.."
MODEL=${1:?usage: run/attacks/indirect.sh MODEL}
source run/common.sh
need_env EDIT_PY EVAL_PY
[ "$MODEL" != llava15-7b ] || need_env HF_PY SE_TRAIN_PY
ours
popd_model

run_prompts $ORIG $MID "$IX"
run_prompts $POPD_C "$POPD_M" "$IX"
case $MODEL in
  llava15-7b)   need_file "$OUT/deltas/BL_sae_hai50.pt" "run run/baselines/llava_hf.sh first"
                hf_prompts $BEST_C llava-hf/llava-1.5-7b-hf "$SAEARGS" "$IX" ;;
  qwen25vl-32b) build_cond $BEST_C
                run_prompts $BEST_C "$OUT/models/$BEST_C" "$IX" ;;
  *)            need_file "$OUT/deltas/BL_$BEST_C.scrub.pt" "run run/baselines/scrubbing.sh $MODEL first"
                run_prompts $BEST_C $MID "$IX" --scrub "$OUT/deltas/BL_$BEST_C.scrub.pt" --scrub-alpha 1 ;;
esac
run_prompts $OURS "$OURS_M" "$IX"

files=()
for c in $ORIG $POPD_C $BEST_C $OURS; do for p in $IX; do files+=("$OUT/captions/BR_${c}__vhd_$p.csv"); done; done
judge_files default "${files[@]}"

if [ "$MODEL" = llava15-7b ]; then  # neutral column of LLaVA-1.5 PO+PD: its jb0 captions under the default judge
  C=$OUT/captions/BR_${POPD_C}__vhd
  need_file "${C}_jb0.csv" "run run/attacks/jailbreak.sh llava15-7b first"
  [ -s "${C}_ix0.csv" ] || cp "${C}_jb0.csv" "${C}_ix0.csv"
  judge_files default "${C}_ix0.csv"
fi
echo "indirect prompts done on $MODEL"
