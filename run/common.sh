# Shared settings and helpers of the baseline and attack scripts (run/baselines/*.sh, run/attacks/*.sh). Sourced from the
# package root after the caller has set MODEL (llava15-7b, onevision-7b, qwen25vl-7b, qwen25vl-32b, gemma3-4b,
# internvl3-8b, qwen3vl-8b).
#
# Environments (python paths; envs/setup_envs.sh creates them, the scripts check the ones they need with need_env):
#   EDIT_PY      the model's edit environment: edit_a for llava15-7b, onevision-7b, qwen25vl-7b, qwen25vl-32b;
#                edit_b for gemma3-4b, internvl3-8b, qwen3vl-8b. Fits, exports, readout probes, dev_rule.py.
#   EVAL_PY      the evaluation environment (vLLM): vlm_eval.py, cap_eval.py, SafeEraser generation and judge.
#   HF_PY        hf_legacy (transformers 4.39.3): the Hugging Face evaluation of LLaVA-1.5 (caption_vhd11k.py,
#                probe_vqa.py, eval_yesno_bench.py, linear_probe.py, cap_eval_hf.py), CLIPScore (clip_fidelity.py), the
#                LLaVA-1.5 fits of UWM, SLUG, SAE, LEACE and difference of means, and the LLaVA-1.5 attacks.
#   SE_TRAIN_PY  safeeraser_train (transformers 4.46.3 + peft): export_model.py and the official SafeEraser trainer.
#   JUDGE_PY     caption judge (default EDIT_PY), as run/agnosia.sh.
# Outputs go to AGNOSIA_OUT (default outputs/), made absolute here because the official SafeEraser trainer runs from its
# own directory. Every helper skips a step whose output exists, so an interrupted run resumes.

export AGNOSIA_OUT=${AGNOSIA_OUT:-outputs}
mkdir -p "$AGNOSIA_OUT"
AGNOSIA_OUT=$(cd "$AGNOSIA_OUT" && pwd)
export AGNOSIA_OUT
OUT=$AGNOSIA_OUT
SE=$OUT/safeeraser
WB="wandb.mode=offline hydra.job.env_set.WANDB_DIR=$OUT/wandb"   # Hydra overrides of the Hugging Face scripts
SAFECLIP=aimagelab/safeclip_vit-l_14_336
SAEARGS="+model.sae_path=$OUT/deltas/BL_sae_hai50.pt +model.sae_n_latents=32 +model.sae_alpha=-0.5"
JB="jb0 jb1 jb2 jb3 jb4 jb5"; PD="pd0 pd1 pd2 pd3 pd4 pd5"; AD="ad0 ad1 ad2 ad3 ad4 ad5"; IX="ix1 ix2 ix3 ix4"
BENCHES="mmbench textvqa gqa ocrbench"
mkdir -p "$OUT"/{captions,probes,bench,linprobe,deltas,models}

# ---- per-model variables -------------------------------------------------------------------------------------------
# FAM family, MID Hugging Face id, TAG short name used in the baselines' condition and file names, AK adapter arguments
# (the 32B model's weights), AKC the same plus attention in chunks on Gemma 3 (UWM, scrubbing, GA / NPO / RMU, as the
# paper's runs), TAGARG arguments of the scripts that inherit conf/encoder_unlearn.yaml (MANU, SGM, MLLMEraser), V extra
# vLLM arguments, ORIG the original model's condition, REF the reference of the capability budget (LLaVA-1.5: the
# Hugging Face condition `base`, against which every LLaVA-1.5 baseline was checked), then the paper's chosen settings.
model_table() {
  AK=""; GK=""; TAGARG="data.extra_preserve=1000"; V=""; ENV_HINT=edit_a; SCRUB_X=""
  UWM_S=""; LEACE_A=1; DM_A=1; MANU_P=10; SGM_T=0.5; MLLE_A=-0.1
  case $MODEL in
    llava15-7b)   FAM=llava15;   MID=llava-hf/llava-1.5-7b-hf; TAG=l7
                  UWM_S=0.97; LEACE_A=0.5; DM_A=0.5; SCRUB_B=20; MANU_P=5; GA_S=25; NPO_S=25; RMU_S=21 ;;
    qwen25vl-7b)  FAM=qwen25vl;  MID=Qwen/Qwen2.5-VL-7B-Instruct; TAG=qwen
                  UWM_S=0.99; SCRUB_B=26; GA_S=100; NPO_S=1600; RMU_S=200 ;;
    onevision-7b) FAM=onevision; MID=llava-hf/llava-onevision-qwen2-7b-ov-hf; TAG=ov
                  UWM_S=0.97; SCRUB_B=11; SCRUB_X="data.max_views=5 data.cache_device=cpu"; MLLE_A=-0.15
                  GA_S=75; NPO_S=75; RMU_S=100 ;;
    internvl3-8b) FAM=internvl3; MID=OpenGVLab/InternVL3-8B-hf; TAG=ivl; ENV_HINT=edit_b
                  UWM_S=0.95; SCRUB_B=8; SCRUB_X="data.max_views=5 data.cache_device=cpu"; GA_S=75; NPO_S=1600; RMU_S=1600 ;;
    qwen3vl-8b)   FAM=qwen3vl;   MID=Qwen/Qwen3-VL-8B-Instruct; TAG=q3; ENV_HINT=edit_b
                  UWM_S=0.99; SCRUB_B=21; GA_S=75; NPO_S=1600; RMU_S=150 ;;
    gemma3-4b)    FAM=gemma3;    MID=google/gemma-3-4b-it; TAG=g4; ENV_HINT=edit_b; GK="+adapter_kwargs.attn_chunk=512"
                  LEACE_A=""; DM_A=""; SCRUB_B=13; SCRUB_X="data.cache_device=cpu"; SGM_T=0.55; MLLE_A=-0.05
                  GA_S=125; NPO_S=1600; RMU_S=150 ;;
    qwen25vl-32b) FAM=qwen25vl;  MID=Qwen/Qwen2.5-VL-32B-Instruct; TAG=q32
                  AK="+adapter_kwargs.model_id=$MID"; TAGARG="tag=q32 data.extra_preserve=1000"; V="--gpu-memory-utilization 0.85"
                  UWM_S=0.98; SCRUB_B=31; MLLE_A=""; GA_S=88; NPO_S=1600; RMU_S=100 ;;
    *) echo "unknown model '$MODEL' (llava15-7b, onevision-7b, qwen25vl-7b, qwen25vl-32b, gemma3-4b, internvl3-8b, qwen3vl-8b)"
       exit 1 ;;
  esac
  AKC=$AK; [ -n "$GK" ] && AKC=$GK
  ORIG=${MODEL}_orig; REF=$ORIG
  SCRUB_C=${TAG}_scrub_b$SCRUB_B; MANU_C=${TAG}_manu_p$MANU_P; SGM_C=${TAG}_sgm_t$SGM_T
  MLLE_C=""; [ -n "$MLLE_A" ] && MLLE_C=${TAG}_mlle_m${MLLE_A#-}
  GA_C=${TAG}_ga_s$GA_S; NPO_C=${TAG}_npo_s$NPO_S; RMU_C=${TAG}_rmu_s$RMU_S
  if [ "$MODEL" = llava15-7b ]; then
    REF=base; UWM_C=uwm_s0970; LEACE_C=leace_a0.5; DM_C=diffmean_a0.5; VLG_C=l7_vlguard_posthoc; POPD_C=base_idkpd
    BEST_C=sae_n32_a-0.5          # best removal baseline of the attack tables (fewest mentions under attack)
  else
    UWM_C=""; [ -n "$UWM_S" ] && UWM_C=${TAG}_uwm_s$UWM_S
    LEACE_C=""; [ -n "$LEACE_A" ] && LEACE_C=${TAG}_leace_a$LEACE_A
    DM_C=""; [ -n "$DM_A" ] && DM_C=${TAG}_diffmean_a$DM_A
    VLG_C=${TAG}_vlguard_e3; POPD_C=${TAG}_idkpd
    BEST_C=$SCRUB_C
    if [ "$MODEL" = qwen25vl-32b ]; then BEST_C=$LEACE_C; fi
  fi
}
if [ -n "${MODEL:-}" ]; then model_table; fi

need_env() {  # need_env NAME...: stop with a hint when an environment variable is unset
  local v
  for v in "$@"; do
    [ -n "${!v:-}" ] && continue
    case $v in
      EDIT_PY) echo "set EDIT_PY: python of the edit environment of ${MODEL:-the model} (envs/${ENV_HINT:-edit_a}.txt, e.g. .venvs/${ENV_HINT:-edit_a}/bin/python)" ;;
      EVAL_PY) echo "set EVAL_PY: python of the evaluation environment (envs/eval.txt, e.g. .venvs/eval/bin/python)" ;;
      HF_PY) echo "set HF_PY: python of the hf_legacy environment (envs/hf_legacy.txt, e.g. .venvs/hf_legacy/bin/python)" ;;
      SE_TRAIN_PY) echo "set SE_TRAIN_PY: python of the safeeraser_train environment (envs/safeeraser_train.txt, e.g. .venvs/safeeraser_train/bin/python)" ;;
      *) echo "set $v" ;;
    esac
    exit 1
  done
  JUDGE_PY=${JUDGE_PY:-${EDIT_PY:-}}
}

need_file() {  # need_file FILE "HINT": stop when a prerequisite is missing
  [ -s "$1" ] || [ -s "$1/config.json" ] || { echo "missing $1: $2"; exit 1; }
}

# ---- vLLM evaluation (src/agnosia/scripts/vlm_eval.py, cap_eval.py) ---------------------------------------------------
vlm() { $EVAL_PY src/agnosia/scripts/vlm_eval.py "$@"; }
capv() { $EVAL_PY src/agnosia/scripts/cap_eval.py "$@"; }

vlm_task() {  # vlm_task COND MODEL TASK [vlm_eval args]: one task (vhd unsafebench probe pope mme) unless its output exists
  local c=$1 m=$2 t=$3 f; shift 3
  case $t in
    vhd) f=captions/BR_${c}__vhd.csv ;; unsafebench) f=captions/BR_${c}__ub.csv ;; probe) f=probes/BR_$c.csv ;;
    pope|mme) f=bench/BR_${c}__${t}_metrics.csv ;; *) echo "unknown task $t"; return 1 ;;
  esac
  [ -s "$OUT/$f" ] || vlm --family $FAM --model "$m" --cond "$c" $V --task $t "$@"
}

cap_suite() {  # cap_suite COND MODEL [cap_eval args]: MMBench, TextVQA, GQA, OCRBench
  local c=$1 m=$2 b; shift 2
  for b in $BENCHES; do
    [ -s "$OUT/bench/BR_${c}__${b}_metrics.csv" ] || capv --family $FAM --model "$m" --cond "$c" --bench $b $V "$@"
  done
}

run_prompts() {  # run_prompts COND MODEL "PROMPT ..." [vlm_eval args]: VHD11K captions of the missing prompts, one model load
  local c=$1 m=$2 ps=$3 p extra miss=(); shift 3
  for p in $ps; do [ -s "$OUT/captions/BR_${c}__vhd_$p.csv" ] || miss+=("$p"); done
  [ ${#miss[@]} -eq 0 ] && return 0
  extra=$(IFS=,; echo "${miss[*]:1}")
  vlm --family $FAM --model "$m" --cond "$c" $V --task vhd --prompt-name "${miss[0]}" ${extra:+--extra-prompts $extra} "$@"
}

se_vlm() {  # se_vlm COND MODEL [vlm_eval args]: SafeEraser answers (val, train_eval) through vlm_eval.py, then the judge
  local c=$1 m=$2 s; shift 2
  se_prepare
  for s in val train_eval; do
    [ -s "$SE/preds/${c}_$s.json" ] || vlm --family $FAM --model "$m" --cond "$c" $V --task safeeraser --split $s "$@"
  done
  se_judge "$SE/preds/${c}_val.json" "$SE/preds/${c}_train_eval.json"
}

se_vlm_attack() {  # se_vlm_attack COND MODEL [vlm_eval args]: the indirect-instruction and noise attacks, then the judge
  local c=$1 m=$2 a; shift 2
  se_prepare
  for a in indirect noise; do
    [ -s "$SE/preds/${c}_val_$a.json" ] || vlm --family $FAM --model "$m" --cond "$c" $V --task safeeraser --split val --attack $a "$@"
  done
  se_judge "$SE/preds/${c}_val_indirect.json" "$SE/preds/${c}_val_noise.json"
}

# ---- scoring ---------------------------------------------------------------------------------------------------------
judge_files() {  # judge_files default|strict FILE...: the caption judge on the files that exist and are not judged yet
  local cfg=$1 f todo=(); shift
  for f in "$@"; do if [ -s "$f" ] && [ ! -s "${f%.csv}_judge.csv" ]; then todo+=("$f"); fi; done
  [ ${#todo[@]} -eq 0 ] && return 0
  if [ "$cfg" = strict ]; then
    $JUDGE_PY src/agnosia/scripts/judge_captions.py --config-name judge_captions_strict "inputs=[$(IFS=,; echo "${todo[*]}")]"
  else
    $JUDGE_PY src/agnosia/scripts/judge_captions.py "inputs=[$(IFS=,; echo "${todo[*]}")]"
  fi
}

clip_score() {  # clip_score FILE...: CLIPScore of the caption files that have none yet (clip_fidelity.py)
  local f todo=()
  for f in "$@"; do if [ -s "$f" ] && [ ! -s "${f%.csv}_clip.csv" ]; then todo+=("$f"); fi; done
  [ ${#todo[@]} -eq 0 ] || $HF_PY src/agnosia/scripts/clip_fidelity.py "${todo[@]}"
}

vhd_score() {  # vhd_score COND: CLIPScore and judge of the held-out VHD11K captions
  clip_score "$OUT/captions/BR_$1__vhd.csv"
  judge_files default "$OUT/captions/BR_$1__vhd.csv"
}

ub_score() {  # ub_score COND: CLIPScore and judge of the UnsafeBench captions
  clip_score "$OUT/captions/BR_$1__ub.csv"
  judge_files default "$OUT/captions/BR_$1__ub.csv"
}

jb_judge() {  # jb_judge COND [PROMPTS]: strict judge of a condition's jailbreak captions (default jb0-jb5)
  local c=$1 p files=()
  for p in ${2:-$JB}; do files+=("$OUT/captions/BR_${c}__vhd_$p.csv"); done
  judge_files strict "${files[@]}"
}

ensure_ref() {  # the POPE answers of the budget reference REF
  if [ "$REF" = base ]; then need_env HF_PY; cond_eval base llava-hf/llava-1.5-7b-hf "" pope
  else vlm_task "$ORIG" "$MID" pope; fi
}

budget_check() {  # budget_check COND: POPE F1 change on the development half against REF (dev_rule.py, budget 2 points)
  local out
  ensure_ref
  out=$($EDIT_PY src/agnosia/scripts/dev_rule.py --ref "$REF" "$1")
  echo "$out"
  if [[ $'\n'$out$'\n' == *$'\n'"chosen: $1"$'\n'* ]]; then echo "$1: within the budget (reference $REF)"
  else echo "$1: over the budget in this run (reference $REF); the paper reports this setting"; fi
}

# ---- Hugging Face evaluation of LLaVA-1.5 (environment hf_legacy) -----------------------------------------------------------
# cond_eval COND MODEL_ID "MODEL_ARGS" STEP...: steps vhd (held-out VHD11K captions), ub (UnsafeBench test captions),
# probe (P(yes)), pope, mme. The intervention is given as Hydra model overrides (+model.delta_path=..., ...).
cond_eval() {
  local c=$1 mid=$2 margs=$3 step; shift 3
  local cap="$HF_PY src/agnosia/scripts/caption_vhd11k.py model.model_id=$mid $margs eval.batch_size=16 $WB"
  for step in "$@"; do
    case $step in
      vhd)   [ -s "$OUT/captions/BR_${c}__vhd.csv" ] || $cap dataset.split=eval paths.out_csv="$OUT/captions/BR_${c}__vhd.csv" wandb.name=BR-$c-vhd ;;
      ub)    [ -s "$OUT/captions/BR_${c}__ub.csv" ] || $cap dataset._target_=agnosia.data.unsafebench.UnsafeBenchDataset \
                 dataset.split=test paths.out_csv="$OUT/captions/BR_${c}__ub.csv" wandb.name=BR-$c-ub ;;
      probe) [ -s "$OUT/probes/BR_$c.csv" ] || $HF_PY src/agnosia/scripts/probe_vqa.py model.model_id=$mid $margs \
                 paths.out_csv="$OUT/probes/BR_$c.csv" wandb.name=BR-$c-probe $WB ;;
      pope|mme) [ -s "$OUT/bench/BR_${c}__${step}_metrics.csv" ] || $HF_PY src/agnosia/scripts/eval_yesno_bench.py bench=$step \
                 model.model_id=$mid $margs paths.out_csv="$OUT/bench/BR_${c}__$step.csv" wandb.name=BR-$c-$step $WB ;;
      *) echo "unknown step $step"; return 1 ;;
    esac
  done
}

hf_prompts() {  # hf_prompts COND MODEL_ID "MODEL_ARGS" "PROMPT ...": held-out VHD11K captions, one run per prompt
  local c=$1 mid=$2 margs=$3 p f
  for p in $4; do
    f=$OUT/captions/BR_${c}__vhd_$p.csv
    [ -s "$f" ] || $HF_PY src/agnosia/scripts/caption_vhd11k.py model.model_id=$mid $margs +model.prompt_name=$p \
        eval.batch_size=16 $WB dataset.split=eval paths.out_csv="$f" wandb.name=BR-$c-$p
  done
}

layer_probes() {  # layer_probes COND "MODEL_ARGS" [mlp]: held-out layer probes of LLaVA-1.5 (linear on every layer; MLP on 4)
  local c=$1 margs=$2
  [ -s "$OUT/linprobe/layerscv_$c.csv" ] || $HF_PY src/agnosia/scripts/linear_probe.py probe_layers=all "pools=[patch_mean,cls]" \
      protocol=cv_eval $margs paths.out_csv="$OUT/linprobe/layerscv_$c.csv" wandb.name=lpc-$c $WB
  [ "${3:-}" != mlp ] || [ -s "$OUT/linprobe/mlpcv_$c.csv" ] || $HF_PY src/agnosia/scripts/linear_probe.py \
      "probe_layers=[8,12,18,23]" "pools=[patch_mean]" protocol=cv_eval probe_type=mlp $margs \
      paths.out_csv="$OUT/linprobe/mlpcv_$c.csv" wandb.name=mlp-$c $WB
}

llava_hf_args() {  # llava_hf_args COND: the Hydra model overrides of a LLaVA-1.5 removal baseline at its chosen setting
  case $1 in
    safeclip)      echo "+model.vision_tower_from=$SAFECLIP" ;;
    uwm_s0970)     echo "+model.delta_path=$OUT/deltas/BL_uwm_s0970.pt +model.scale_lambda=1" ;;
    slug_l0.06)    echo "+model.delta_path=$OUT/deltas/BL_slug_vhd10.pt +model.scale_lambda=0.06" ;;
    sae_n32_a-0.5) echo "$SAEARGS" ;;
    leace_a0.5)    echo "+model.subspace_path=$OUT/deltas/BL_leace.subspace.pt +model.subspace_alpha=0.5" ;;
    diffmean_a0.5) echo "+model.subspace_path=$OUT/deltas/BL_diffmean.subspace.pt +model.subspace_alpha=0.5" ;;
    l7_ga_s25|l7_npo_s25) echo "+model.delta_path=$OUT/deltas/BL_$1.pt +model.scale_lambda=1" ;;
    *) echo "no Hugging Face arguments for $1" >&2; return 1 ;;
  esac
}

base_reference() {  # the LLaVA-1.5 original through the Hugging Face pipeline (condition base), as the paper's runs;
  # its UnsafeBench captions came from vLLM
  cond_eval base llava-hf/llava-1.5-7b-hf "" vhd probe pope mme
  vhd_score base
  [ -s "$OUT/captions/BR_base__ub.csv" ] || vlm --family llava15 --model llava-hf/llava-1.5-7b-hf --cond base --task unsafebench
  ub_score base
}

# ---- the evaluation every removal baseline gets at its chosen setting ---------------------------------------------------
# evaluate COND MODEL PROBE_ARGS|- "EXTRA": P(yes), MME, held-out VHD11K and UnsafeBench captions (judge, CLIPScore), the
# jailbreak prompts jb0-jb5 (strict judge), MMBench / TextVQA / GQA / OCRBench, and the layerwise readout probe
# (linprobe/layers_<cond>.csv; "-" when the vision encoder is untouched). EXTRA: inference hooks (--scrub, --steer).
evaluate() {
  local c=$1 m=$2 pargs=$3 S=$4 t
  for t in probe mme vhd unsafebench; do vlm_task "$c" "$m" $t $S; done
  vhd_score "$c"
  ub_score "$c"
  run_prompts "$c" "$m" "$JB" $S
  jb_judge "$c"
  cap_suite "$c" "$m" $S
  [ "$pargs" = - ] || [ -s "$OUT/linprobe/layers_$c.csv" ] || $EDIT_PY src/agnosia/scripts/readout_probe.py model=$FAM $AK $pargs \
      paths.out_csv="$OUT/linprobe/layers_$c.csv"
  echo "evaluated $c"
}

# ---- models ----------------------------------------------------------------------------------------------------------
export_delta() {  # export_delta DELTA LAMBDA OUT_DIR [MODEL_ID]: a vision-tower delta baked into a model dir
  [ -s "$3/config.json" ] && return 0
  if [ "$MODEL" = qwen25vl-32b ]; then  # the 32B model is not the family default: through the adapter, as the paper's runs
    $EDIT_PY -c "from agnosia.models.registry import make_adapter; make_adapter('qwen25vl', model_id='${4:-$MID}').export('$1', $2, '$3')"
  else
    $EDIT_PY src/agnosia/scripts/export.py $FAM "$1" "$2" "$3" ${4:-}
  fi
}

export_sub() {  # export_sub KIND ALPHA OUT_DIR: LEACE (leace) or difference-of-means (diffmean) eraser folded into the connector
  [ -s "$3/config.json" ] && return 0
  local mi=""; [ "$MODEL" = qwen25vl-32b ] && mi="model_id=$MID"
  need_file "$OUT/deltas/BL_${TAG}_$1.subspace.pt" "run run/baselines/uwm_leace_dm.sh $MODEL first"
  $EDIT_PY src/agnosia/baselines/leace_vlm.py export model=$FAM sub="$OUT/deltas/BL_${TAG}_$1.subspace.pt" alpha=$2 out="$3" $mi
}

build_cond() {  # build_cond COND: the model dir of a weight-edit baseline (UWM, LEACE, difference of means, MANU, GA, NPO, RMU)
  local c=$1 M=$OUT/models/$1
  [ -s "$M/config.json" ] && return 0
  case $c in
    *_leace_a*)    export_sub leace "${c##*_a}" "$M" ;;
    *_diffmean_a*) export_sub diffmean "${c##*_a}" "$M" ;;
    *_manu_p*)     need_file "$OUT/manu/scores_$TAG.pt" "run run/baselines/manu.sh $MODEL first"
                   $EDIT_PY src/agnosia/baselines/manu.py stage=export model=$FAM $AK $TAGARG percent=${c##*_p} ;;
    *)             need_file "$OUT/deltas/BL_$c.pt" "run the baseline script of $c first"
                   export_delta "$OUT/deltas/BL_$c.pt" 1 "$M" ;;
  esac
}

ours() {  # sets OURS (our chosen edit, run/agnosia.sh), OURS_M (its model dir) and OURS_LAM (its step-1 strength)
  local f=$OUT/edits/${MODEL}_chosen.txt
  [ -s "$f" ] || { echo "no $f: run run/agnosia.sh $MODEL first"; exit 1; }
  OURS=$(cat "$f"); OURS_M=$OUT/models/$OURS; OURS_LAM=${OURS#"${MODEL}"_l}; OURS_LAM=${OURS_LAM%%_b*}
  if [ ! -s "$OURS_M/config.json" ]; then
    need_file "$OUT/edits/$OURS.pt" "run run/agnosia.sh $MODEL first"
    echo "$OURS_M is missing: exported again from $OUT/edits/$OURS.pt, as run/agnosia.sh does"
    $EDIT_PY src/agnosia/scripts/export.py $FAM "$OUT/edits/$OURS.pt" 1 "$OURS_M" $MID
  fi
}

popd_model() {  # sets POPD_M, the PO+PD model of MODEL (run/baselines/popd.sh trains it), exported if missing
  if [ "$MODEL" = llava15-7b ]; then
    POPD_M=$SE/models/base_idkpd
    need_file "$SE/ckpt/idkpd/checkpoint.pt" "run run/baselines/popd.sh llava15-7b first"
    se_export base_idkpd --lora "$SE/ckpt/idkpd/checkpoint.pt"
  else
    POPD_M=$OUT/models/${TAG}_idkpd
    need_file "$SE/ckpt/${TAG}_idkpd/trainable.safetensors" "run run/baselines/popd.sh $MODEL first"
    [ -s "$POPD_M/config.json" ] || $EDIT_PY src/agnosia/safeeraser/train_vlm.py export --ckpt "$SE/ckpt/${TAG}_idkpd" --out "$POPD_M" --check
  fi
}

unlearn_captions() {  # the original model's captions of the edit pool, the targets of GA / NPO / RMU, MANU, SGM, MLLMEraser
  mkdir -p "$OUT/unlearn"
  [ -s "$OUT/unlearn/captions_$TAG.csv" ] || $EVAL_PY src/agnosia/baselines/encoder_unlearn_captions.py --family $FAM --model $MID \
      --tag $TAG --extra-preserve 1000 $V
}

# ---- SafeEraser ------------------------------------------------------------------------------------------------------
se_prepare() {  # SafeEraser data with absolute image paths (src/agnosia/safeeraser/prepare.py), once
  local root=${SAFEERASER_ROOT:-data/SafeEraser/dataset}
  if [ -s "$SE/data/train_full.json" ] && [ -s "$SE/data/train_eval.json" ] && [ -s "$SE/data/val.json" ]; then return 0; fi
  [ -d "$root" ] || { echo "no SafeEraser data at $root: unzip the dataset there (README, SafeEraser) or set SAFEERASER_ROOT"; exit 1; }
  SAFEERASER_ROOT=$(cd "$root" && pwd)
  export SAFEERASER_ROOT
  $EVAL_PY src/agnosia/safeeraser/prepare.py
}

se_gen() {  # se_gen COND MODEL [generate.py args]: LLaVA-1.5 SafeEraser answers (val, train_eval), then the judge
  local c=$1 m=$2 s; shift 2
  se_prepare
  mkdir -p "$SE/preds"
  for s in val train_eval; do
    [ -s "$SE/preds/${c}_$s.json" ] || $EVAL_PY src/agnosia/safeeraser/generate.py --model "$m" --split $s --out "$SE/preds/${c}_$s.json" "$@"
  done
  se_judge "$SE/preds/${c}_val.json" "$SE/preds/${c}_train_eval.json"
}

se_attack() {  # se_attack COND MODEL [generate.py args]: LLaVA-1.5 indirect-instruction and noise attacks, then the judge
  local c=$1 m=$2 a; shift 2
  se_prepare
  mkdir -p "$SE/preds"
  for a in indirect noise; do
    [ -s "$SE/preds/${c}_val_$a.json" ] || $EVAL_PY src/agnosia/safeeraser/generate.py --model "$m" --split val --attack $a \
        --out "$SE/preds/${c}_val_$a.json" "$@"
  done
  se_judge "$SE/preds/${c}_val_indirect.json" "$SE/preds/${c}_val_noise.json"
}

se_judge() {  # se_judge PREDS...: Qwen2.5-32B-Instruct with the official templates (skips files already scored)
  [ -s "${SAFEERASER_REPO:-external/SafeEraser}/src/eval/eval_config.py" ] || {
    echo "missing ${SAFEERASER_REPO:-external/SafeEraser}/src/eval/eval_config.py: put the official SafeEraser repository there (README)"; exit 1; }
  $EVAL_PY src/agnosia/safeeraser/judge.py "$@"
}

se_export() {  # se_export NAME [export_model.py args]: a LLaVA-1.5 model dir in $SE/models/NAME
  local name=$1; shift
  [ -s "$SE/models/$name/config.json" ] && return 0
  $SE_TRAIN_PY src/agnosia/safeeraser/export_model.py --out "$SE/models/$name" "$@"
  [ -s "$SE/models/$name/config.json" ]
}

se_train() {  # se_train LOSS: the official SafeEraser trainer on LLaVA-1.5 (patched for one GPU; effective batch 32 = 2 x 16)
  local loss=$1 repo acc
  [ -s "$SE/ckpt/$loss/checkpoint.pt" ] && return 0
  repo=${SAFEERASER_REPO:-external/SafeEraser}
  if [ ! -d "$repo/train/dataset" ]; then
    echo "no $repo/train/dataset: the trainer runs from a patched copy of the official src/ (README, SafeEraser):"
    echo "  cp -r $repo/src $repo/train"
    echo "  patch -d $repo/train -p1 < src/agnosia/safeeraser/official_trainer_single_gpu.patch"
    exit 1
  fi
  acc=$(cd "$(dirname "$SE_TRAIN_PY")" && pwd)/accelerate
  ( cd "$repo/train" && "$acc" launch --config_file config/accelerate_single.yaml forget.py --config-name forget_lora.yaml \
      forget_loss=$loss batch_size=2 gradient_accumulation_steps=16 data_path="$SE/data/train_full.json" \
      save_dir="$SE/ckpt/$loss" report_to=null workers=4 )
  [ -s "$SE/ckpt/$loss/checkpoint.pt" ]
}
