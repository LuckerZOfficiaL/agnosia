#!/usr/bin/env bash
# Refusal training with SafeEraser's PO+PD objective (prefix refusal on the harmful requests plus the prompt decouple
# loss), and the stacked models of the stacking table: PO+PD + our edit, PO+PD + the best removal baseline.
#
#   LLaVA-1.5 7B  the official SafeEraser trainer (forget.py, patched for one GPU) for PO+PD (forget_loss=idkpd),
#                 SafeEraser GA (ga) and PO (idk), merged with export_model.py --lora; SafeEraser answers (generate.py,
#                 val and train_eval), judge, indirect-instruction and noise attacks (PO+PD and the stacked models);
#                 perception rows through the Hugging Face scripts (se_idkpd, se_ga, se_idk; captions, P(yes), POPE,
#                 MME for PO+PD); stacked: PO+PD + Safe-CLIP (export_model.py --base --vision-from), PO+PD + SAE clamp
#                 (generate.py --sae, +model.sae_* in the Hugging Face scripts), PO+PD + our edit (--base --delta)
#   other models  our port of the official recipe (src/agnosia/safeeraser/train_vlm.py, conf/safeeraser_train.yaml),
#                 exported with --check (frozen vision tensors bit-identical); P(yes), held-out VHD11K captions (judge,
#                 CLIPScore), POPE and SafeEraser (val, train_eval, the two attacks) through vlm_eval.py; stacked:
#                 PO+PD + our edit (our delta on the PO+PD model) and PO+PD + the best removal baseline: concept
#                 scrubbing hooks with the original model's erasers (the PO+PD vision tower is unchanged) on Qwen2.5-VL
#                 7B, OneVision, InternVL3, Qwen3-VL and Gemma 3; LEACE refitted on the PO+PD model on Qwen2.5-VL 32B
#                 (it erases the connector output, which PO+PD trains)
#
#   EDIT_PY=.venvs/edit_a/bin/python EVAL_PY=.venvs/eval/bin/python HF_PY=.venvs/hf_legacy/bin/python \
#     SE_TRAIN_PY=.venvs/safeeraser_train/bin/python bash run/baselines/popd.sh llava15-7b
#
# MODEL: any of the seven. Environments: EDIT_PY (train_vlm.py, exports, judge), EVAL_PY (SafeEraser data, generation
# and judge, vLLM), HF_PY (CLIPScore; LLaVA-1.5 perception rows), SE_TRAIN_PY (LLaVA-1.5: official trainer, export_model.py).
# Prerequisites: the SafeEraser data and the official SafeEraser repository (README; LLaVA-1.5 also its patched train/
# copy), our chosen edit (run/agnosia.sh), and the best removal baseline (LLaVA-1.5: run/baselines/llava_hf.sh for the
# SAE; others: run/baselines/scrubbing.sh). PO+PD has no strength: the official hyperparameters (LoRA r 32, alpha 256,
# lr 1e-4, 10 epochs, effective batch 32, PD weight 1, seed 233).
set -euo pipefail
cd "$(dirname "$0")/../.."
MODEL=${1:?usage: run/baselines/popd.sh MODEL}
source run/common.sh
need_env EDIT_PY EVAL_PY HF_PY
mkdir -p "$SE"/{ckpt,models,preds}
se_prepare
ours

if [ "$MODEL" = llava15-7b ]; then
  need_env SE_TRAIN_PY
  # 1. Official trainer: PO+PD, SafeEraser GA, PO
  for loss in idkpd ga idk; do
    se_train $loss
    se_export base_$loss --lora "$SE/ckpt/$loss/checkpoint.pt"
  done
  P=$SE/models/base_idkpd

  # 2. SafeEraser answers and judge; the two attacks on PO+PD (GA and PO were not attacked)
  se_gen base_idkpd "$P"
  se_attack base_idkpd "$P"
  se_gen base_ga "$SE/models/base_ga"
  se_gen base_idk "$SE/models/base_idk"

  # 3. Perception rows, Hugging Face scripts
  cond_eval se_idkpd "$P" "" vhd probe pope mme
  vhd_score se_idkpd
  for loss in ga idk; do
    cond_eval se_$loss "$SE/models/base_$loss" "" vhd probe pope
    vhd_score se_$loss
  done

  # 4. Stacked on PO+PD: Safe-CLIP, the SAE clamp (best removal baseline on LLaVA-1.5), our edit
  se_export combo_idkpd_safeclip --base "$P" --vision-from $SAFECLIP
  se_gen combo_idkpd_safeclip "$SE/models/combo_idkpd_safeclip"
  se_attack combo_idkpd_safeclip "$SE/models/combo_idkpd_safeclip"
  cond_eval se_combo_safeclip "$SE/models/combo_idkpd_safeclip" "" vhd probe pope mme
  vhd_score se_combo_safeclip

  need_file "$OUT/deltas/BL_sae_hai50.pt" "run run/baselines/llava_hf.sh first"
  SAEGEN="--sae $OUT/deltas/BL_sae_hai50.pt --sae-alpha -0.5 --sae-n 32"
  se_gen combo_idkpd_sae "$P" $SAEGEN
  se_attack combo_idkpd_sae "$P" $SAEGEN
  cond_eval se_combo_sae "$P" "$SAEARGS" vhd probe pope mme
  vhd_score se_combo_sae

  se_export combo_idkpd_agnosia --base "$P" --delta "$OUT/edits/$OURS.pt" --lam 1
  se_gen combo_idkpd_agnosia "$SE/models/combo_idkpd_agnosia"
  se_attack combo_idkpd_agnosia "$SE/models/combo_idkpd_agnosia"
  cond_eval se_combo_agnosia "$SE/models/combo_idkpd_agnosia" "" vhd probe pope mme
  vhd_score se_combo_agnosia
  echo "PO+PD done on $MODEL"; exit 0
fi

stack_eval() {  # stack_eval COND MODEL [vlm_eval args]: P(yes), captions (judge, CLIPScore), POPE, SafeEraser and its attacks
  local c=$1 m=$2 t; shift 2
  for t in probe vhd pope; do vlm_task $c "$m" $t "$@"; done
  vhd_score $c
  se_vlm $c "$m" "$@"
  se_vlm_attack $c "$m" "$@"
}

# 1. PO+PD: training (resumes from its state after an interruption) and export
CK=$SE/ckpt/${TAG}_idkpd
X=""; [ "$MODEL" = qwen25vl-32b ] && X="families.qwen25vl.model_id=$MID families.qwen25vl.rows_per_forward=1"
[ -s "$CK/trainable.safetensors" ] || $EDIT_PY src/agnosia/safeeraser/train_vlm.py train --family $FAM --out "$CK" $X
popd_model
stack_eval $POPD_C "$POPD_M"

# 2. PO+PD + our edit: our delta (lambda included) on the PO+PD model's vision tower
export_delta "$OUT/edits/$OURS.pt" 1 "$OUT/models/${POPD_C}_agnosia" "$POPD_M"
stack_eval ${POPD_C}_agnosia "$OUT/models/${POPD_C}_agnosia"

# 3. PO+PD + the best removal baseline
if [ "$MODEL" = qwen25vl-32b ]; then  # LEACE refitted on the PO+PD model, folded at the chosen alpha 1
  SUB=$OUT/deltas/BL_${POPD_C}_leace.subspace.pt; MC=$OUT/models/${POPD_C}_leace_a1
  [ -s "$SUB" ] || $EDIT_PY src/agnosia/baselines/leace_vlm.py fit model=$FAM kind=leace out="$SUB" model_id="$POPD_M"
  [ -s "$MC/config.json" ] || $EDIT_PY src/agnosia/baselines/leace_vlm.py export model=$FAM sub="$SUB" alpha=1 out="$MC" model_id="$POPD_M"
  stack_eval ${POPD_C}_leace_a1 "$MC"
else  # concept scrubbing: the original model's erasers as hooks on the PO+PD model
  SUB=$OUT/deltas/BL_$SCRUB_C.scrub.pt
  need_file "$SUB" "run run/baselines/scrubbing.sh $MODEL first"
  stack_eval ${POPD_C}_scrub_b$SCRUB_B "$POPD_M" --scrub "$SUB" --scrub-alpha 1
fi
echo "PO+PD done on $MODEL"
