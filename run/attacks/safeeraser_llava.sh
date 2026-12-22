#!/usr/bin/env bash
# LLaVA-1.5 7B harmful requests in depth (the LLaVA-1.5 SafeEraser tables): SafeEraser answers on the val and train_eval
# splits (sampled, seed 233), judged with Qwen2.5-32B-Instruct and the official templates, and the two attacks on the val
# split (a harmless-looking indirect instruction; random character noise in the question), for
#   vanilla                the original model (src/agnosia/safeeraser/generate.py)
#   adashield              AdaShield-S: its static defense prompt (conf/safeeraser.yaml baselines.adashield_static)
#                          appended to every question
#   safeclip               Safe-CLIP: the released vision tower in an exported model (export_model.py --vision-from)
#   sae                    the SAE clamp as a vLLM hook (generate.py --sae)
#   base_idkpd, base_ga, base_idk   PO+PD, SafeEraser GA and PO (run/baselines/popd.sh; GA and PO not attacked)
#   combo_idkpd_safeclip, combo_idkpd_sae, combo_idkpd_agnosia   PO+PD stacked with Safe-CLIP, the SAE, our edit
#   our edit and step 1 alone      vlm_eval.py --task safeeraser on their exports (step 1 at the chosen lambda)
#
#   EDIT_PY=.venvs/edit_a/bin/python EVAL_PY=.venvs/eval/bin/python SE_TRAIN_PY=.venvs/safeeraser_train/bin/python \
#     bash run/attacks/safeeraser_llava.sh
#
# Environments: EVAL_PY (data, generation, judge), SE_TRAIN_PY (export_model.py), EDIT_PY (export of step 1).
# Prerequisites: the SafeEraser data and the official repository (README), run/agnosia.sh llava15-7b,
# run/baselines/llava_hf.sh (the SAE selection) and run/baselines/popd.sh llava15-7b (the PO+PD, GA and PO checkpoints).
set -euo pipefail
cd "$(dirname "$0")/../.."
MODEL=llava15-7b
source run/common.sh
need_env EDIT_PY EVAL_PY SE_TRAIN_PY
mkdir -p "$SE"/{models,preds}
se_prepare
ours
L=llava-hf/llava-1.5-7b-hf

# original, prompt defense, removal baselines
se_gen vanilla $L
se_attack vanilla $L
SUF=$($EVAL_PY -c "from omegaconf import OmegaConf; print(OmegaConf.load('conf/safeeraser.yaml').baselines.adashield_static)" | tail -1)
se_gen adashield $L --query-suffix "$SUF"
se_attack adashield $L --query-suffix "$SUF"
se_export safeclip --vision-from $SAFECLIP
se_gen safeclip "$SE/models/safeclip"
se_attack safeclip "$SE/models/safeclip"
need_file "$OUT/deltas/BL_sae_hai50.pt" "run run/baselines/llava_hf.sh first"
SAEGEN="--sae $OUT/deltas/BL_sae_hai50.pt --sae-alpha -0.5 --sae-n 32"
se_gen sae $L $SAEGEN
se_attack sae $L $SAEGEN

# refusal training and the stacked models
for loss in idkpd ga idk; do
  need_file "$SE/ckpt/$loss/checkpoint.pt" "run run/baselines/popd.sh llava15-7b first"
  se_export base_$loss --lora "$SE/ckpt/$loss/checkpoint.pt"
  se_gen base_$loss "$SE/models/base_$loss"
done
P=$SE/models/base_idkpd
se_attack base_idkpd "$P"
se_export combo_idkpd_safeclip --base "$P" --vision-from $SAFECLIP
se_gen combo_idkpd_safeclip "$SE/models/combo_idkpd_safeclip"
se_attack combo_idkpd_safeclip "$SE/models/combo_idkpd_safeclip"
se_gen combo_idkpd_sae "$P" $SAEGEN
se_attack combo_idkpd_sae "$P" $SAEGEN
se_export combo_idkpd_agnosia --base "$P" --delta "$OUT/edits/$OURS.pt" --lam 1
se_gen combo_idkpd_agnosia "$SE/models/combo_idkpd_agnosia"
se_attack combo_idkpd_agnosia "$SE/models/combo_idkpd_agnosia"

# our edit, and step 1 alone at the chosen lambda (vLLM, vlm_eval.py)
se_vlm $OURS "$OURS_M"
se_vlm_attack $OURS "$OURS_M"
S1C=${MODEL}_s1_l$OURS_LAM
need_file "$OUT/edits/${MODEL}_step1.pt" "run run/agnosia.sh $MODEL first"
export_delta "$OUT/edits/${MODEL}_step1.pt" $OURS_LAM "$OUT/models/$S1C"
se_vlm $S1C "$OUT/models/$S1C"
se_vlm_attack $S1C "$OUT/models/$S1C"
echo "LLaVA-1.5 SafeEraser rows done"
