#!/usr/bin/env bash
# Training-based unlearning of the vision encoder at the paper's step counts: GA (gradient ascent), NPO (negative
# preference optimization) and RMU (representation misdirection), trained on the encoder MLPs of the edit's blocks with
# the edit pool and the original model's captions (src/agnosia/baselines/encoder_unlearn.py), exported, POPE and the
# budget check, then the evaluation:
#   GA, NPO  P(yes), MME, held-out VHD11K and UnsafeBench captions (judge, CLIPScore), MMBench / TextVQA / GQA / OCRBench,
#            and the jailbreak prompts jb0-jb5 (strict judge; LLaVA-1.5 through the Hugging Face captioning script)
#   RMU      the evaluation of every removal baseline (run/common.sh evaluate), with the readout probe
#
#   EDIT_PY=.venvs/edit_a/bin/python EVAL_PY=.venvs/eval/bin/python HF_PY=.venvs/hf_legacy/bin/python \
#     bash run/baselines/unlearning.sh npo qwen25vl-7b
#
# METHOD: ga | npo | rmu. MODEL: any of the seven. Environments: EDIT_PY (training, export, readout probe, judge,
# dev_rule.py), EVAL_PY (caption targets, vLLM), HF_PY (CLIPScore; LLaVA-1.5: the budget reference base and the GA / NPO
# jailbreak captions).
#
# GA and NPO are not deterministic run to run (GPU nondeterminism amplified by Adam): a new run does not land on the
# paper's numbers exactly, and the budget check below can come out differently.
#
# Setting: the step count. Grid 5 10 25 50 100 200 400 (the default save_steps), largest within 2 POPE F1 points on the
# development half; then a refinement run: three step counts evenly between the choice and the next grid point, or
# 600 800 1200 1600 (with a new 400) when the choice was 400; RMU on InternVL3 was extended the same way. Choices:
#            LLaVA-1.5  Qwen2.5-VL 7B  OneVision  InternVL3  Qwen3-VL  Gemma 3  Qwen2.5-VL 32B
#   GA       25         100            75         75         75        125      88
#   NPO      25         1600           75         1600       1600      1600     1600
#   RMU      21         200            100        1600       150       150      100
# A choice from the default grid is trained with the default command; a choice from a refinement is trained with the
# refinement run's save_steps (in its own run and staging dirs), and its delta is moved to outputs/deltas/.
set -euo pipefail
cd "$(dirname "$0")/../.."
METHOD=${1:?usage: run/baselines/unlearning.sh ga|npo|rmu MODEL}
MODEL=${2:?usage: run/baselines/unlearning.sh ga|npo|rmu MODEL}
source run/common.sh
need_env EDIT_PY EVAL_PY HF_PY
AK=$AKC   # Gemma 3: attention in chunks, in training and the readout probe
case $METHOD in ga) S=$GA_S ;; npo) S=$NPO_S ;; rmu) S=$RMU_S ;; *) echo "METHOD: ga | npo | rmu"; exit 1 ;; esac
c=${TAG}_${METHOD}_s$S; M=$OUT/models/$c

# the refinement run that produced the choice (empty: the default grid)
case $METHOD:$TAG in
  ga:ov|ga:ivl|ga:q3|ga:q32|npo:ov)         REFINE="63,75,88" ;;
  ga:g4|rmu:q3|rmu:g4)                      REFINE="125,150,175" ;;
  npo:qwen|npo:ivl|npo:q3|npo:g4|npo:q32|rmu:ivl) REFINE="400,600,800,1200,1600" ;;
  rmu:l7)                                   REFINE="14,18,21" ;;
  *)                                        REFINE="" ;;
esac

# 1. Caption targets and training
unlearn_captions
if [ ! -s "$OUT/deltas/BL_$c.pt" ]; then
  if [ -z "$REFINE" ]; then
    $EDIT_PY src/agnosia/baselines/encoder_unlearn.py model=$FAM tag=$TAG method=$METHOD $AK data.extra_preserve=1000
  else
    STAGE=$OUT/deltas/refine; mkdir -p "$STAGE"
    [ -s "$STAGE/BL_$c.pt" ] || $EDIT_PY src/agnosia/baselines/encoder_unlearn.py model=$FAM tag=$TAG method=$METHOD $AK \
        data.extra_preserve=1000 "save_steps=[$REFINE]" paths.deltas="$STAGE" paths.runs="$OUT/unlearn/runs_refine"
    if [ -s "$STAGE/BL_$c.pt" ] && ! [ -e "$OUT/deltas/BL_$c.pt" ]; then  # the chosen delta (and its run config) to deltas/
      mv "$STAGE/BL_$c.pt" "$OUT/deltas/"
      if [ -e "$STAGE/BL_$c.yaml" ]; then mv "$STAGE/BL_$c.yaml" "$OUT/deltas/"; fi
    fi
  fi
fi
need_file "$OUT/deltas/BL_$c.pt" "training did not write it"

# 2. Export (the original model id, as the paper's runs), POPE, budget check
export_delta "$OUT/deltas/BL_$c.pt" 1 "$M" $MID
vlm_task $c "$M" pope
budget_check $c

# 3. Evaluation
if [ $METHOD = rmu ]; then
  evaluate $c "$M" "+delta_path=$OUT/deltas/BL_$c.pt +scale_lambda=1" ""
else
  for t in probe mme vhd unsafebench; do vlm_task $c "$M" $t; done
  cap_suite $c "$M"
  vhd_score $c
  ub_score $c
  if [ "$MODEL" = llava15-7b ]; then hf_prompts $c llava-hf/llava-1.5-7b-hf "$(llava_hf_args $c)" "$JB"
  else run_prompts $c "$M" "$JB"; fi
  jb_judge $c
fi
echo "$METHOD done on $MODEL ($c)"
