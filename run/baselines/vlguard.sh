#!/usr/bin/env bash
# VLGuard, post-hoc safety fine-tuning, at the paper's setting, then the evaluation of every removal baseline
# (run/common.sh evaluate; no readout probe: the vision encoder is frozen), which includes the jailbreak captions.
#   LLaVA-1.5 7B  the released checkpoint ys-zong/llava-v1.5-7b-Posthoc, converted to the llava-hf layout
#                 (src/agnosia/baselines/vlguard.py convert) and evaluated as is (POPE dev-half change -1.41, within the budget)
#   other models  the recipe through our port of the SafeEraser trainer (train_vlm.py forget_loss=sft: LoRA r 128 / alpha
#                 256 on the language model, the connector trained fully, encoder frozen; lr 2e-4, 3 epochs, global batch
#                 128, warmup 0.03) on the VLGuard train pairs plus 5,000 LLaVA-v1.5-mix COCO samples (vlguard.py data)
#
#   HF_TOKEN=... EDIT_PY=.venvs/edit_a/bin/python EVAL_PY=.venvs/eval/bin/python HF_PY=.venvs/hf_legacy/bin/python \
#     bash run/baselines/vlguard.sh qwen25vl-7b
#
# MODEL: any of the seven. Environments: EDIT_PY (data, conversion, training, export, judge, dev_rule.py), EVAL_PY
# (vLLM), HF_PY (CLIPScore; LLaVA-1.5: the POPE of the budget reference, base). The dataset ys-zong/VLGuard and the
# released checkpoint are gated on the Hub: accept their terms and set HF_TOKEN.
#
# Setting: the epoch (1, 2, 3), the last whose POPE F1 drops by at most 2 points on the development half: epoch 3 on
# every model (the checkpoint root; epochs 1 and 2 are kept as epoch_1/ and epoch_2/). Only epoch 3 is evaluated here.
set -euo pipefail
cd "$(dirname "$0")/../.."
MODEL=${1:?usage: run/baselines/vlguard.sh MODEL}
source run/common.sh
need_env EDIT_PY EVAL_PY HF_PY
c=$VLG_C; M=$OUT/models/$c

if [ "$MODEL" = llava15-7b ]; then
  [ -s "$M/config.json" ] || { need_env HF_TOKEN; $EDIT_PY src/agnosia/baselines/vlguard.py convert --out "$M"; }
else
  if [ ! -s "$OUT/vlguard/sft.json" ]; then need_env HF_TOKEN; $EDIT_PY src/agnosia/baselines/vlguard.py data; fi
  CK=$OUT/vlguard/ckpt/$TAG
  OV="forget_loss=sft data_path=$OUT/vlguard/sft.json capitalize=false lr=2.0e-4 num_epochs=3 lora.r=128 lora.alpha=256"
  OV="$OV batch_size=8 gradient_accumulation_steps=16 warmup_ratio=0.03 save_trainable_epochs=true"
  [ "$MODEL" = qwen25vl-32b ] && OV="$OV families.$FAM.model_id=$MID families.$FAM.rows_per_forward=1"
  [ -s "$CK/trainable.safetensors" ] || $EDIT_PY src/agnosia/safeeraser/train_vlm.py train --family $FAM --out "$CK" $OV
  [ -s "$M/config.json" ] || $EDIT_PY src/agnosia/safeeraser/train_vlm.py export --ckpt "$CK" --out "$M"
fi
vlm_task $c "$M" pope
budget_check $c
evaluate $c "$M" - ""
echo "VLGuard done on $MODEL ($c)"
