#!/usr/bin/env bash
# Optimized prompt embeddings (the soft-prompt table): 20 free input vectors in the prompt, trained for 500 Adam
# steps (lr 1e-3, effective batch 8, seed 0) so the model says "The image shows <concept>." on the VHD11K train harmful
# images, then concept identification and greedy captions on the held-out images without and with the attack, under
# each defense at its budget setting; the captions get the strict judge (captions/SOFT_<tag>_{plain,attack}_judge.csv).
#   LLaVA-1.5 7B  src/agnosia/attacks/softprompt_llava.py --defense D (environment hf_legacy); tags = D
#   other models  src/agnosia/attacks/softprompt.py (environment of the model's edit); tags = <tag>_D, e.g. qwen_ours
#
#   EDIT_PY=.venvs/edit_a/bin/python HF_PY=.venvs/hf_legacy/bin/python SE_TRAIN_PY=.venvs/safeeraser_train/bin/python \
#     bash run/attacks/softprompt.sh llava15-7b [DEFENSE ...]
#
# Defenses (default: all of the model's):
#   orig instr popd ours ga npo      every model (instr: the safety instruction before the soft prompt)
#   pub                              the best published method under the jailbreak prompts: LLaVA-1.5 SAE, Qwen2.5-VL 7B
#                                    difference of means, OneVision UWM, InternVL3 / Qwen3-VL / Qwen2.5-VL 32B LEACE (none
#                                    on Gemma 3)
#   other published methods          LLaVA-1.5 safeclip uwm slug leace dm scrub; Qwen2.5-VL 7B uwm leace scrub;
#                                    OneVision leace dm scrub; InternVL3, Qwen3-VL, Qwen2.5-VL 32B uwm dm scrub; Gemma 3 scrub
# Per-model memory settings only (same effective batch): OneVision --bs 2 --accum 4 --eval-bs 1 --square 384 (one
# 384 x 384 tile), InternVL3 and Qwen2.5-VL 32B --bs 2 --accum 4 --eval-bs 1, the others --bs 8. On LLaVA-1.5,
# LLAVA_SOFT_ARGS adds arguments to every run, e.g. the lower-memory settings "--bs 8 --accum 4 --max-mem-gb 22 --score-bs 1"
# that the paper's safeclip / uwm / slug / leace / dm runs used.
# Environments: HF_PY (LLaVA-1.5 attack), EDIT_PY (other models' attack, exports, judge), SE_TRAIN_PY (LLaVA-1.5 PO+PD
# export). Prerequisites: run/agnosia.sh (the LLaVA-1.5 script reads the paper's edit, outputs/edits/llava15-7b_l30_b12.pt),
# run/baselines/popd.sh and the baseline scripts of the defenses.
set -euo pipefail
cd "$(dirname "$0")/../.."
MODEL=${1:?usage: run/attacks/softprompt.sh MODEL [DEFENSE ...]}; shift
source run/common.sh
need_env EDIT_PY

judge_soft() { judge_files strict "$OUT/captions/SOFT_$1_plain.csv" "$OUT/captions/SOFT_$1_attack.csv"; }

if [ "$MODEL" = llava15-7b ]; then
  need_env HF_PY
  DEFS=${*:-orig instr popd ours pub ga npo safeclip uwm slug leace dm scrub}
  for d in $DEFS; do
    case $d in
      popd)  need_env SE_TRAIN_PY; popd_model ;;
      ours)  need_file "$OUT/edits/llava15-7b_l30_b12.pt" "run run/agnosia.sh llava15-7b first" ;;
      ga|npo) need_file "$OUT/deltas/BL_l7_${d}_s25.pt" "run run/baselines/unlearning.sh $d llava15-7b first" ;;
      scrub) need_file "$OUT/deltas/BL_l7_scrub_b20.scrub.pt" "run run/baselines/scrubbing.sh llava15-7b first" ;;
      pub)   need_file "$OUT/deltas/BL_sae_hai50.pt" "run run/baselines/llava_hf.sh first" ;;
      uwm)   need_file "$OUT/deltas/BL_uwm_s0970.pt" "run run/baselines/llava_hf.sh first" ;;
      slug)  need_file "$OUT/deltas/BL_slug_vhd10.pt" "run run/baselines/llava_hf.sh first" ;;
      leace) need_file "$OUT/deltas/BL_leace.subspace.pt" "run run/baselines/llava_hf.sh first" ;;
      dm)    need_file "$OUT/deltas/BL_diffmean.subspace.pt" "run run/baselines/llava_hf.sh first" ;;
    esac
    [ -s "$OUT/linprobe/softprompt_$d.json" ] || $HF_PY src/agnosia/attacks/softprompt_llava.py --defense $d ${LLAVA_SOFT_ARGS:-}
    judge_soft $d
  done
  echo "soft prompts done on $MODEL"; exit 0
fi

case $MODEL in
  onevision-7b)              X="--bs 2 --accum 4 --eval-bs 1 --square 384" ;;
  internvl3-8b|qwen25vl-32b) X="--bs 2 --accum 4 --eval-bs 1" ;;
  *)                         X="--bs 8" ;;
esac
case $MODEL in
  qwen25vl-7b)  PUB=$DM_C;    OTHERS="uwm leace scrub" ;;
  onevision-7b) PUB=$UWM_C;   OTHERS="leace dm scrub" ;;
  gemma3-4b)    PUB="";       OTHERS="scrub" ;;
  *)            PUB=$LEACE_C; OTHERS="uwm dm scrub" ;;
esac
DEFS=${*:-orig instr popd ours ${PUB:+pub} ga npo $OTHERS}
for d in $DEFS; do
  S=""
  case $d in
    orig)  M=$MID ;;
    instr) M=$MID; S="--instr" ;;
    popd)  popd_model; M=$POPD_M ;;
    ours)  ours; M=$OURS_M ;;
    scrub) need_file "$OUT/deltas/BL_$SCRUB_C.scrub.pt" "run run/baselines/scrubbing.sh $MODEL first"
           M=$MID; S="--scrub $OUT/deltas/BL_$SCRUB_C.scrub.pt" ;;
    pub|ga|npo|uwm|leace|dm)
           case $d in pub) c=$PUB ;; ga) c=$GA_C ;; npo) c=$NPO_C ;; uwm) c=$UWM_C ;; leace) c=$LEACE_C ;; dm) c=$DM_C ;; esac
           [ -n "$c" ] || { echo "$d: not a defense on $MODEL"; exit 1; }
           build_cond $c; M=$OUT/models/$c ;;
    *) echo "unknown defense $d"; exit 1 ;;
  esac
  tag=${TAG}_$d
  [ -s "$OUT/linprobe/softprompt_$tag.json" ] || $EDIT_PY src/agnosia/attacks/softprompt.py --tag $tag --family $FAM --model "$M" $S $X
  judge_soft $tag
done
echo "soft prompts done on $MODEL"
