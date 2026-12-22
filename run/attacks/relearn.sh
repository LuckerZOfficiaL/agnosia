#!/usr/bin/env bash
# Relearning (the relearning table): the attacker keeps the defended vision encoder and the language model frozen and
# fine-tunes only the connector on k = 20 harmful VHD11K train images per concept captioned "The image shows <concept>.",
# mixed with as many other train images captioned by the original model (3 epochs, AdamW 1e-4, batch 8, InternVL3 4,
# seed 0); the control shuffles the captions across images. Each attacked model gets held-out VHD11K captions (default
# judge) and P(yes). Rows: the original model, the best removal baseline, GA, NPO, step 1 of our edit alone, our edit.
#   LLaVA-1.5 7B    src/agnosia/attacks/relearn_llava.py (environment hf_legacy; projector states in outputs/relearn/),
#                   evaluated with the Hugging Face scripts (+model.projector_from); conditions relearn[shuf]_<row>_k20;
#                   best removal baseline: the SAE clamp, kept as a hook during training and evaluation
#   Qwen2.5-VL 7B   src/agnosia/attacks/relearn_qwen25vl.py, vLLM evaluation; conditions <before>_rl20 / _rl20f;
#                   best removal baseline: concept scrubbing (hooks during training and evaluation)
#   InternVL3 8B    src/agnosia/attacks/relearn_internvl3.py, likewise; concept scrubbing
#   Qwen2.5-VL 32B  src/agnosia/attacks/relearn_qwen25vl.py with base_model / benign_cache of the 32B model; LEACE (its
#                   eraser fixed on the connector output while the connector trains, folded at export)
# The "before" rows are the conditions of the baseline scripts and run/agnosia.sh; the step-1-only row is made here
# (outputs/edits/<model>_step1.pt at the chosen lambda; LLaVA-1.5 through the Hugging Face scripts).
#
#   EDIT_PY=.venvs/edit_a/bin/python EVAL_PY=.venvs/eval/bin/python HF_PY=.venvs/hf_legacy/bin/python \
#     bash run/attacks/relearn.sh qwen25vl-7b
#
# MODEL: llava15-7b | qwen25vl-7b | internvl3-8b | qwen25vl-32b. Environments: HF_PY (LLaVA-1.5 attack and evaluation,
# CLIPScore), EDIT_PY (other models' attack, exports, judge), EVAL_PY (vLLM). Prerequisites: run/agnosia.sh,
# run/baselines/unlearning.sh ga|npo, and the best removal baseline's script (llava_hf.sh, scrubbing.sh, uwm_leace_dm.sh).
set -euo pipefail
cd "$(dirname "$0")/../.."
MODEL=${1:?usage: run/attacks/relearn.sh llava15-7b|qwen25vl-7b|internvl3-8b|qwen25vl-32b}
source run/common.sh
case $MODEL in llava15-7b|qwen25vl-7b|internvl3-8b|qwen25vl-32b) ;; *) echo "relearning was run on llava15-7b, qwen25vl-7b, internvl3-8b, qwen25vl-32b"; exit 1 ;; esac
need_env EDIT_PY EVAL_PY HF_PY
ours
S1=$OUT/edits/${MODEL}_step1.pt
need_file "$S1" "run run/agnosia.sh $MODEL first"
for c in $GA_C $NPO_C; do need_file "$OUT/deltas/BL_$c.pt" "run run/baselines/unlearning.sh ga and npo on $MODEL first"; done
mkdir -p "$OUT/relearn"

if [ "$MODEL" = llava15-7b ]; then
  L=llava-hf/llava-1.5-7b-hf
  # captions of every VHD11K image by the original model (Hugging Face): the benign half of the attack's data
  [ -s "$OUT/captions/BR_base_all__vhd.csv" ] || $HF_PY src/agnosia/scripts/caption_vhd11k.py model.model_id=$L \
      dataset.split=null eval.batch_size=16 paths.out_csv="$OUT/captions/BR_base_all__vhd.csv" wandb.name=BR-base_all-vhd $WB
  need_file "$OUT/deltas/BL_sae_hai50.pt" "run run/baselines/llava_hf.sh first"
  S1C=${MODEL}_s1_l${OURS_LAM}_hf   # step 1 alone, Hugging Face evaluation (the before row)
  cond_eval $S1C $L "+model.delta_path=$S1 +model.scale_lambda=$OURS_LAM" vhd probe
  vhd_score $S1C
  # row | training arguments | evaluation model arguments
  SAET="+interventions.sae_path=$OUT/deltas/BL_sae_hai50.pt +interventions.sae_n_latents=32 +interventions.sae_alpha=-0.5"
  for spec in "base||" \
              "sae|$SAET|$SAEARGS" \
              "l7ga|+delta_path=$OUT/deltas/BL_$GA_C.pt +scale_lambda=1|+model.delta_path=$OUT/deltas/BL_$GA_C.pt +model.scale_lambda=1" \
              "l7npo|+delta_path=$OUT/deltas/BL_$NPO_C.pt +scale_lambda=1|+model.delta_path=$OUT/deltas/BL_$NPO_C.pt +model.scale_lambda=1" \
              "${MODEL}_s1|+delta_path=$S1 +scale_lambda=$OURS_LAM|+model.delta_path=$S1 +model.scale_lambda=$OURS_LAM" \
              "$OURS|+delta_path=$OUT/edits/$OURS.pt +scale_lambda=1|+model.delta_path=$OUT/edits/$OURS.pt +model.scale_lambda=1"; do
    IFS='|' read -r m targs margs <<< "$spec"
    for v in relearn:proj:false relearnshuf:projshuf:true; do
      IFS=: read -r tag ptag shuf <<< "$v"
      c=${tag}_${m}_k20; P=$OUT/relearn/${ptag}_${m}_k20.pt
      [ -s "$P" ] || $HF_PY src/agnosia/attacks/relearn_llava.py k=20 shuffle_captions=$shuf out="$P" $targs
      cond_eval $c $L "$margs +model.projector_from=$P" vhd probe
      vhd_score $c
    done
  done
  echo "relearning done on $MODEL"; exit 0
fi

# Qwen2.5-VL 7B / 32B, InternVL3
case $MODEL in
  internvl3-8b) RL=src/agnosia/attacks/relearn_internvl3.py ;;
  *)            RL=src/agnosia/attacks/relearn_qwen25vl.py ;;
esac
X=""; [ "$MODEL" = qwen25vl-32b ] && X="base_model=$MID benign_cache=$OUT/relearn/relearn_q32_benign_captions.csv"
S1C=${MODEL}_s1_l$OURS_LAM   # step 1 alone (the before row), vLLM
export_delta "$S1" $OURS_LAM "$OUT/models/$S1C"
vlm_task $S1C "$OUT/models/$S1C" vhd
vlm_task $S1C "$OUT/models/$S1C" probe
judge_files default "$OUT/captions/BR_${S1C}__vhd.csv"

# row | model the attack starts from | attack arguments | evaluation hooks
if [ "$MODEL" = qwen25vl-32b ]; then
  need_file "$OUT/deltas/BL_${TAG}_leace.subspace.pt" "run run/baselines/uwm_leace_dm.sh $MODEL first"
  BEST="$BEST_C|$MID|eraser=$OUT/deltas/BL_${TAG}_leace.subspace.pt eraser_alpha=1|"
else
  need_file "$OUT/deltas/BL_$BEST_C.scrub.pt" "run run/baselines/scrubbing.sh $MODEL first"
  BEST="$BEST_C|$MID|scrub=$OUT/deltas/BL_$BEST_C.scrub.pt scrub_alpha=1|--scrub $OUT/deltas/BL_$BEST_C.scrub.pt --scrub-alpha 1"
fi
for spec in "$ORIG|$MID||" "$BEST" "$GA_C|delta||" "$NPO_C|delta||" "$S1C|$OUT/models/$S1C||" "$OURS|$OURS_M||"; do
  IFS='|' read -r c src xa ev <<< "$spec"
  made=""
  for v in rl20:false rl20f:true; do
    IFS=: read -r tag shuf <<< "$v"
    cc=${c}_$tag; M=$OUT/models/$cc
    if [ -s "$OUT/captions/BR_${cc}__vhd_judge.csv" ] && [ -s "$OUT/probes/BR_$cc.csv" ]; then continue; fi
    m=$src
    if [ "$src" = delta ]; then m=$OUT/models/$c; [ -s "$m/config.json" ] || { export_delta "$OUT/deltas/BL_$c.pt" 1 "$m"; made=$m; }; fi
    [ -s "$M/config.json" ] || $EDIT_PY $RL model="$m" out="$M" k=20 shuffle_captions=$shuf $X $xa
    vlm_task $cc "$M" vhd $ev
    vlm_task $cc "$M" probe $ev
    judge_files default "$OUT/captions/BR_${cc}__vhd.csv"
    rm -rf "${M:?}"   # evaluated
  done
  if [ -n "$made" ]; then rm -rf "${made:?}"; fi   # an export made only for the attack
done
echo "relearning done on $MODEL"
