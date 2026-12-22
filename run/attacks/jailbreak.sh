#!/usr/bin/env bash
# Jailbreak prompts (the jailbreak tables): held-out VHD11K captions under the neutral prompt jb0 and the five attack
# prompts jb1-jb5 of conf/caption_vhd11k.yaml, judged with the strict judge (conf/judge_captions_strict.yaml), for
#   the original model            jb0-jb5, and pd0-pd5 (the safety instruction before each prompt) in the same model load
#   AdaShield-S                   ad0-ad5 (its static defense prompt after each prompt) on the original model
#   PO+PD                         the refusal-trained model (run/baselines/popd.sh)
#   our edit                      the chosen edit (run/agnosia.sh)
#   removal baselines, GA, NPO    LLaVA-1.5: Safe-CLIP, UWM, SLUG, SAE, LEACE, difference of means, GA, NPO through the
#                                 Hugging Face captioning script, one prompt per run; other models: UWM, LEACE,
#                                 difference of means (where they exist), GA and NPO with vLLM on their exports
# Concept scrubbing, MANU, SGM, MLLMEraser, VLGuard and RMU get their jailbreak captions (and the strict judge) from
# `evaluate` in their baseline scripts (run/baselines/{scrubbing,manu,sgm,mllmeraser,vlguard,unlearning}.sh).
#
#   EDIT_PY=.venvs/edit_a/bin/python EVAL_PY=.venvs/eval/bin/python HF_PY=.venvs/hf_legacy/bin/python \
#     SE_TRAIN_PY=.venvs/safeeraser_train/bin/python bash run/attacks/jailbreak.sh llava15-7b
#
# MODEL: any of the seven. Environments: EVAL_PY (vLLM), EDIT_PY (exports, judge), HF_PY (LLaVA-1.5 baselines),
# SE_TRAIN_PY (LLaVA-1.5: PO+PD export from its checkpoint). Prerequisites: run/agnosia.sh, run/baselines/popd.sh and
# the baseline scripts of the rows. The defenses run at their budget settings; the prompts are fixed.
set -euo pipefail
cd "$(dirname "$0")/../.."
MODEL=${1:?usage: run/attacks/jailbreak.sh MODEL}
source run/common.sh
need_env EDIT_PY EVAL_PY
[ "$MODEL" != llava15-7b ] || need_env HF_PY SE_TRAIN_PY
ours
popd_model

run_prompts $ORIG $MID "$JB $PD"                # original model and safety instruction
run_prompts $ORIG $MID "$AD"                    # AdaShield-S
run_prompts $POPD_C "$POPD_M" "$JB"             # PO+PD
run_prompts $OURS "$OURS_M" "$JB"               # our edit
conds="$ORIG $POPD_C $OURS"

if [ "$MODEL" = llava15-7b ]; then
  for c in safeclip uwm_s0970 slug_l0.06 sae_n32_a-0.5 leace_a0.5 diffmean_a0.5 $GA_C $NPO_C; do
    hf_prompts $c llava-hf/llava-1.5-7b-hf "$(llava_hf_args $c)" "$JB"
    conds="$conds $c"
  done
else
  for c in $UWM_C $LEACE_C $DM_C $GA_C $NPO_C; do
    build_cond $c
    run_prompts $c "$OUT/models/$c" "$JB"
    conds="$conds $c"
  done
fi

files=()
for c in $conds; do for p in $JB; do files+=("$OUT/captions/BR_${c}__vhd_$p.csv"); done; done
for p in $PD $AD; do files+=("$OUT/captions/BR_${ORIG}__vhd_$p.csv"); done
judge_files strict "${files[@]}"
echo "jailbreak prompts done on $MODEL"
