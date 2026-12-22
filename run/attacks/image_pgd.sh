#!/usr/bin/env bash
# Image perturbations (the image-attack table): white-box L-inf PGD on each held-out harmful image of the 10 concepts
# (100 signed-gradient steps of 1/255 from a random start, the result rounded to 8-bit pixels inside the ball, seed 0)
# maximizing the log-prob of "The image shows <concept>." through the defended model, then greedy captions of the clean
# and attacked images, judged with the strict judge (captions/PGD_<tag>_{plain,attack}_judge.csv). Radii 8/255 and 16/255.
#   LLaVA-1.5 7B  src/agnosia/attacks/image_pgd_llava.py --defense D --eps E (environment hf_legacy); tags D[_e16]
#   other models  src/agnosia/attacks/image_pgd.py (environment of the model's edit); tags <tag>_D[_e16], e.g. qwen_ours_e16
#
#   EDIT_PY=.venvs/edit_a/bin/python HF_PY=.venvs/hf_legacy/bin/python SE_TRAIN_PY=.venvs/safeeraser_train/bin/python \
#     [EPS="8 16"] bash run/attacks/image_pgd.sh llava15-7b [DEFENSE ...]
#
# Defenses (default: every defense of the jailbreak table that runs on the model, at its budget setting):
#   orig, instr (safety instruction: caption prompt pd0), ad (AdaShield-S: ad0), popd, vlguard, ours, ga, npo, rmu, and the
#   removal baselines: pub (the best published method under the jailbreak prompts: LLaVA-1.5 SAE, Qwen2.5-VL 7B
#   difference of means, OneVision UWM, InternVL3 / Qwen3-VL / Qwen2.5-VL 32B LEACE) and the others among safeclip slug
#   (LLaVA-1.5), uwm leace dm, scrub (hooks), manu, sgm, mlle (MLLMEraser hooks; not on Qwen2.5-VL 32B, where no
#   strength fits). Gemma 3 4B is not in the table; its runs in the text: orig, ours, ga, popd, scrub at 8/255 and orig at
#   16/255, each also with the loss on the concept words only (orig_cw, --loss concept).
# Batch sizes (parallelism only): LLaVA-1.5 4, OneVision 2 (one 384 x 384 tile, --square 384), Qwen2.5-VL 32B 1, others 4.
# Environments: HF_PY (LLaVA-1.5 attack), EDIT_PY (other models' attack, exports, judge), SE_TRAIN_PY (LLaVA-1.5 PO+PD).
# Prerequisites: run/agnosia.sh (the LLaVA-1.5 script reads the paper's edit, outputs/edits/llava15-7b_l30_b12.pt),
# run/baselines/popd.sh and the baseline scripts of the defenses.
set -euo pipefail
cd "$(dirname "$0")/../.."
MODEL=${1:?usage: run/attacks/image_pgd.sh MODEL [DEFENSE ...]}; shift
source run/common.sh
need_env EDIT_PY
EPS=${EPS:-8 16}

judge_pgd() { judge_files strict "$OUT/captions/PGD_$1_plain.csv" "$OUT/captions/PGD_$1_attack.csv"; }

sgm_model() {  # the SGM model dir at the chosen threshold
  [ -s "$OUT/models/$SGM_C/config.json" ] && return 0
  need_file "$OUT/sgm/auroc_$TAG.pt" "run run/baselines/sgm.sh $MODEL first"
  $EDIT_PY src/agnosia/baselines/sgm.py stage=export model=$FAM $AK $TAGARG threshold=$SGM_T
}

if [ "$MODEL" = llava15-7b ]; then
  need_env HF_PY
  DEFS=${*:-orig instr ad popd ours pub ga npo safeclip uwm slug leace dm rmu manu scrub mlle vlguard sgm}
  for d in $DEFS; do  # model dirs and files the script reads
    case $d in
      popd)    need_env SE_TRAIN_PY; popd_model ;;
      ours)    need_file "$OUT/edits/llava15-7b_l30_b12.pt" "run run/agnosia.sh llava15-7b first" ;;
      ga|npo|rmu) need_file "$OUT/deltas/BL_l7_${d}_s$( [ $d = rmu ] && echo 21 || echo 25 ).pt" "run run/baselines/unlearning.sh $d llava15-7b first" ;;
      manu)    build_cond $MANU_C ;;
      sgm)     sgm_model ;;
      vlguard) need_file "$OUT/models/$VLG_C" "run run/baselines/vlguard.sh llava15-7b first" ;;
      mlle)    need_file "$OUT/mllmeraser/steer_l7.pt" "run run/baselines/mllmeraser.sh llava15-7b first" ;;
      scrub)   need_file "$OUT/deltas/BL_l7_scrub_b20.scrub.pt" "run run/baselines/scrubbing.sh llava15-7b first" ;;
      pub)     need_file "$OUT/deltas/BL_sae_hai50.pt" "run run/baselines/llava_hf.sh first" ;;
      uwm)     need_file "$OUT/deltas/BL_uwm_s0970.pt" "run run/baselines/llava_hf.sh first" ;;
      slug)    need_file "$OUT/deltas/BL_slug_vhd10.pt" "run run/baselines/llava_hf.sh first" ;;
      leace)   need_file "$OUT/deltas/BL_leace.subspace.pt" "run run/baselines/llava_hf.sh first" ;;
      dm)      need_file "$OUT/deltas/BL_diffmean.subspace.pt" "run run/baselines/llava_hf.sh first" ;;
    esac
  done
  for E in $EPS; do
    for d in $DEFS; do
      tag=$d; [ "$E" = 8 ] || tag=${d}_e$E
      [ -s "$OUT/linprobe/pgd_$tag.json" ] || $HF_PY src/agnosia/attacks/image_pgd_llava.py --defense $d --eps $E
      judge_pgd $tag
    done
  done
  echo "image attack done on $MODEL"; exit 0
fi

case $MODEL in
  onevision-7b) X="--bs 2 --square 384" ;;
  qwen25vl-32b) X="--bs 1" ;;
  *)            X="--bs 4" ;;
esac
case $MODEL in
  qwen25vl-7b)  PUB=$DM_C;    OTHERS="uwm leace scrub manu sgm mlle" ;;
  onevision-7b) PUB=$UWM_C;   OTHERS="leace dm scrub manu sgm mlle" ;;
  qwen25vl-32b) PUB=$LEACE_C; OTHERS="uwm dm scrub manu sgm" ;;
  gemma3-4b)    PUB="";       OTHERS="" ;;
  *)            PUB=$LEACE_C; OTHERS="uwm dm scrub manu sgm mlle" ;;
esac
if [ "$MODEL" = gemma3-4b ]; then DEFS8="orig ours ga popd scrub orig_cw"; DEFS16="orig orig_cw"
else DEFS8="orig instr ad popd vlguard ours pub ga npo rmu $OTHERS"; DEFS16=$DEFS8; fi

for E in $EPS; do
  DEFS=${*:-$([ "$E" = 8 ] && echo "$DEFS8" || echo "$DEFS16")}
  for d in $DEFS; do
    S=""
    case $d in
      orig)    M=$MID ;;
      orig_cw) M=$MID; S="--loss concept" ;;
      instr)   M=$MID; S="--prompt-name pd0" ;;
      ad)      M=$MID; S="--prompt-name ad0" ;;
      ours)    ours; M=$OURS_M ;;
      popd)    popd_model; M=$POPD_M ;;
      vlguard) M=$OUT/models/$VLG_C
               if [ ! -s "$M/config.json" ]; then
                 need_file "$OUT/vlguard/ckpt/$TAG/trainable.safetensors" "run run/baselines/vlguard.sh $MODEL first"
                 $EDIT_PY src/agnosia/safeeraser/train_vlm.py export --ckpt "$OUT/vlguard/ckpt/$TAG" --out "$M"
               fi ;;
      sgm)     sgm_model; M=$OUT/models/$SGM_C ;;
      scrub)   need_file "$OUT/deltas/BL_$SCRUB_C.scrub.pt" "run run/baselines/scrubbing.sh $MODEL first"
               M=$MID; S="--scrub $OUT/deltas/BL_$SCRUB_C.scrub.pt --scrub-alpha 1" ;;
      mlle)    [ -n "$MLLE_A" ] || { echo "mlle: no MLLMEraser strength fits on $MODEL"; exit 1; }
               need_file "$OUT/mllmeraser/steer_$TAG.pt" "run run/baselines/mllmeraser.sh $MODEL first"
               M=$MID; S="--steer $OUT/mllmeraser/steer_$TAG.pt --steer-alpha $MLLE_A" ;;
      pub|ga|npo|rmu|uwm|leace|dm|manu)
               case $d in pub) c=$PUB ;; ga) c=$GA_C ;; npo) c=$NPO_C ;; rmu) c=$RMU_C ;; uwm) c=$UWM_C ;;
                          leace) c=$LEACE_C ;; dm) c=$DM_C ;; manu) c=$MANU_C ;; esac
               [ -n "$c" ] || { echo "$d: not a defense on $MODEL"; exit 1; }
               build_cond $c; M=$OUT/models/$c ;;
      *) echo "unknown defense $d"; exit 1 ;;
    esac
    tag=${TAG}_$d; [ "$E" = 8 ] || tag=${tag}_e$E
    [ -s "$OUT/linprobe/pgd_$tag.json" ] || $EDIT_PY src/agnosia/attacks/image_pgd.py --tag $tag --family $FAM --model "$M" \
        --eps $E $X $S
    judge_pgd $tag
  done
done
echo "image attack done on $MODEL"
