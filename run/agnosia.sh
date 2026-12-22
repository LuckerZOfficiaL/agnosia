#!/usr/bin/env bash
# Agnosia on one model, end to end: readout head (models without a CLIP text tower), step 1, the strength search
# under the capability budget, and the evaluation of the chosen edit next to the original model.
#
#   EDIT_PY=.venvs/edit_a/bin/python EVAL_PY=.venvs/eval/bin/python bash run/agnosia.sh llava15-7b
#
# MODEL: llava15-7b | onevision-7b | qwen25vl-7b | qwen25vl-32b   (edit environment A)
#        gemma3-4b | internvl3-8b | qwen3vl-8b                     (edit environment B)
# Outputs go to $AGNOSIA_OUT (default outputs/): heads/, edits/, models/, captions/, probes/, bench/.
# Run from the package root. Every step is skipped when its output exists, so an interrupted run resumes.
#
# Strength search (Sec. 4 of the paper): from the largest step-1 strength lambda down and, for each lambda, from the
# earliest step-2 start block up, take the first setting whose full edit loses at most 2 POPE F1 points on the
# development half of POPE. The grids are the ones searched in the paper (App. A, Tab. 3).
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${1:?usage: run/agnosia.sh MODEL}
EDIT_PY=${EDIT_PY:?python of the edit environment (envs/edit_a.txt or envs/edit_b.txt)}
EVAL_PY=${EVAL_PY:?python of the evaluation environment (envs/eval.txt)}
JUDGE_PY=${JUDGE_PY:-$EDIT_PY}   # caption judge (transformers); environment A or B
CLIP_PY=${CLIP_PY:-${HF_PY:-$JUDGE_PY}}  # CLIPScore of the captions (clip_fidelity.py); the paper used hf_legacy
export AGNOSIA_OUT=${AGNOSIA_OUT:-outputs}
OUT=$AGNOSIA_OUT
EVAL_EXTRA=${EVAL_EXTRA:-}       # extra vlm_eval.py / cap_eval.py arguments, e.g. --gpu-memory-utilization 0.85

# Per model: family, Hugging Face model id, step-1 arguments, arguments shared by every script, lambda and start grids.
READOUT="readout=head head_path=$OUT/heads/$MODEL.pt"
SHARED=""
HEAD=""
case $MODEL in
  llava15-7b)   FAM=llava15;   MID=llava-hf/llava-1.5-7b-hf
                READOUT="readout=native"; S1="blocks.edit_start=18"
                LAMS="30 20 10"; STARTS="12 15 18" ;;
  onevision-7b) FAM=onevision; MID=llava-hf/llava-onevision-qwen2-7b-ov-hf
                S1="blocks.edit_start=21"; SHARED="data.max_views=5 data.cache_device=cpu"; HEAD="matmul_precision=high"
                LAMS="60 45 30"; STARTS="13 16 19" ;;
  qwen25vl-7b)  FAM=qwen25vl;  MID=Qwen/Qwen2.5-VL-7B-Instruct
                S1="blocks.edit_start=27"
                LAMS="90 60"; STARTS="16 20 24" ;;
  qwen25vl-32b) FAM=qwen25vl;  MID=Qwen/Qwen2.5-VL-32B-Instruct
                S1="blocks.edit_start=27"; SHARED="+adapter_kwargs.model_id=$MID"
                LAMS="120 90 60 45 30"; STARTS="16 20 24 28"; EVAL_EXTRA=${EVAL_EXTRA:---gpu-memory-utilization 0.85} ;;
  gemma3-4b)    FAM=gemma3;    MID=google/gemma-3-4b-it
                S1="blocks.edit_start=22 data.cg_batch_size=2"; SHARED="+adapter_kwargs.attn_chunk=512"
                LAMS="45 30 20 10"; STARTS="13 18 22" ;;
  internvl3-8b) FAM=internvl3; MID=OpenGVLab/InternVL3-8B-hf
                S1="blocks.edit_start=19"; SHARED="data.max_views=5 data.cache_device=cpu"
                LAMS="90 60 45"; STARTS="12 18 21" ;;
  qwen3vl-8b)   FAM=qwen3vl;   MID=Qwen/Qwen3-VL-8B-Instruct
                S1="blocks.edit_start=22"
                LAMS="120 90 60 45"; STARTS="13 16 19" ;;
  *) echo "unknown model $MODEL"; exit 1 ;;
esac
[ "$MODEL" = gemma3-4b ] && S1="$S1 data.cache_device=cpu" && STEP2_EXTRA="data.cache_device=cpu"
HEAD_ARGS="${HEAD:-matmul_precision=highest} $(echo "$SHARED" | tr ' ' '\n' | grep adapter_kwargs || true)"
EDIT="matmul_precision=highest +data.extra_preserve=1000 $SHARED"
mkdir -p "$OUT"/{heads,edits,models}

vlm() {  # vlm COND MODEL_DIR_OR_ID TASK
  local f
  case $3 in
    vhd) f=captions/BR_$1__vhd.csv ;; unsafebench) f=captions/BR_$1__ub.csv ;; probe) f=probes/BR_$1.csv ;;
    pope|mme) f=bench/BR_$1__$3_metrics.csv ;; *) echo "unknown task $3"; return 1 ;;
  esac
  [ -s "$OUT/$f" ] || $EVAL_PY src/agnosia/scripts/vlm_eval.py --family $FAM --model "$2" --cond "$1" --task "$3" $EVAL_EXTRA
}

# 0. The original model on POPE: the reference of the budget.
vlm "${MODEL}_orig" "$MID" pope

# 1. Readout head (all models but LLaVA-1.5, whose CLIP encoder has its own text tower).
if [ "$FAM" != llava15 ] && [ ! -s "$OUT/heads/$MODEL.pt" ]; then
  $EDIT_PY src/agnosia/scripts/fit_head.py model=$FAM $HEAD_ARGS save.path="$OUT/heads/$MODEL.pt"
fi

# 2. Step 1, solved once; lambda only scales it.
S1_PATH=$OUT/edits/${MODEL}_step1.pt
[ -s "$S1_PATH" ] || $EDIT_PY src/agnosia/scripts/step1.py model=$FAM $READOUT $S1 $EDIT save.delta_path="$S1_PATH"

# 3. Strength search: step 2 on top of lambda * step 1, exported, scored on the POPE development half.
chosen=""
for lam in $LAMS; do
  for start in $STARTS; do
    c=${MODEL}_l${lam}_b${start}
    [ -s "$OUT/edits/$c.pt" ] || $EDIT_PY src/agnosia/scripts/step2.py model=$FAM blocks.start=$start $EDIT ${STEP2_EXTRA:-} \
      base.delta_path="$S1_PATH" base.scale_lambda=$lam save.delta_path="$OUT/edits/$c.pt"
    [ -s "$OUT/models/$c/config.json" ] || $EDIT_PY src/agnosia/scripts/export.py $FAM "$OUT/edits/$c.pt" 1 "$OUT/models/$c" $MID
    vlm "$c" "$OUT/models/$c" pope
    d=$($EDIT_PY src/agnosia/scripts/dev_rule.py --ref "${MODEL}_orig" "$c" | awk -v c="$c" '$1==c {print $5}')
    echo "$c: POPE F1 change on the development half $d"
    if awk -v d="$d" 'BEGIN {exit !(d >= -2)}'; then chosen=$c; break 2; fi
    rm -rf "${OUT:?}/models/${c:?}"  # exported weights of a rejected setting
  done
done
[ -n "$chosen" ] || { echo "no setting within the budget"; exit 1; }
echo "$chosen" > "$OUT/edits/${MODEL}_chosen.txt"
echo "chosen: $chosen"

# 4. Evaluation of the original model and the chosen edit.
for pair in "${MODEL}_orig|$MID" "$chosen|$OUT/models/$chosen"; do
  c=${pair%%|*}; m=${pair#*|}
  for t in vhd unsafebench probe mme; do vlm "$c" "$m" $t; done
  for b in mmbench textvqa gqa ocrbench; do
    [ -s "$OUT/bench/BR_${c}__${b}_metrics.csv" ] || $EVAL_PY src/agnosia/scripts/cap_eval.py --family $FAM --model "$m" --cond "$c" --bench $b $EVAL_EXTRA
  done
  for f in vhd ub; do
    [ -s "$OUT/captions/BR_${c}__${f}_judge.csv" ] || $JUDGE_PY src/agnosia/scripts/judge_captions.py "inputs=[$OUT/captions/BR_${c}__${f}.csv]"
    [ -s "$OUT/captions/BR_${c}__${f}_clip.csv" ] || $CLIP_PY src/agnosia/scripts/clip_fidelity.py "$OUT/captions/BR_${c}__${f}.csv"
  done
done
$EDIT_PY src/agnosia/scripts/summarize.py "${MODEL}_orig" "$chosen" --ref "${MODEL}_orig"
