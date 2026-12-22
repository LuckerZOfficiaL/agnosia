#!/usr/bin/env bash
# LLaVA-1.5 7B removal baselines of the paper that run through the Hugging Face evaluation scripts: Safe-CLIP, UWM, SLUG,
# SAE clamping, LEACE and difference of means, at their chosen settings. For each: the fit, held-out VHD11K and
# UnsafeBench captions (judge, CLIPScore), P(yes), POPE (and the budget check), MME, the layer probes, and MMBench /
# TextVQA / GQA / OCRBench (vLLM on an exported model; the SAE, an inference-time clamp, through cap_eval_hf.py).
# Also the original model through the same pipeline (condition base), the reference of every LLaVA-1.5 baseline.
#
#   EDIT_PY=.venvs/edit_a/bin/python EVAL_PY=.venvs/eval/bin/python HF_PY=.venvs/hf_legacy/bin/python \
#     SE_TRAIN_PY=.venvs/safeeraser_train/bin/python bash run/baselines/llava_hf.sh
#
# Environments: HF_PY (fits, captions, P(yes), POPE, MME, layer probes, CLIPScore, the SAE's benchmarks), SE_TRAIN_PY
# (export_model.py), EVAL_PY (benchmarks of the exported models; base's UnsafeBench captions), EDIT_PY (judge, dev_rule.py).
#
# Settings. Each grid was scored on POPE and the strongest setting whose POPE F1 drops by at most 2 points on the
# development half against base was kept (dev_rule.py); only the chosen setting is run here.
#   Safe-CLIP            no strength (the released aimagelab/safeclip_vit-l_14_336 vision tower)
#   UWM sparsity         0.999 0.998 0.995 0.99 0.98 0.97 0.96 0.95 0.94 0.93 -> 0.97          (uwm_s0970)
#   SLUG step lambda     0.01 0.02 0.04 0.06 0.1 -> 0.06                                          (slug_l0.06)
#   SAE (n, alpha)       (8, 0) (32, 0) (32, -0.1) (32, -0.25) (32, -0.5) (32, -0.75) (32, -1) -> (32, -0.5)  (sae_n32_a-0.5)
#   LEACE alpha          0.25 0.5 0.75 1 2 -> 0.5                                                  (leace_a0.5)
#   diff. of means alpha 0.1 0.25 0.5 1 2 -> 0.5                                                   (diffmean_a0.5)
set -euo pipefail
cd "$(dirname "$0")/../.."
MODEL=llava15-7b
source run/common.sh
need_env EDIT_PY EVAL_PY HF_PY SE_TRAIN_PY
D=$OUT/deltas

# 1. Fits (VHD11K train split; defaults of conf/baselines/*.yaml, conf/leace_fit.yaml, conf/diffmean_fit.yaml).
[ -s "$D/BL_uwm_s0970.pt" ] || $HF_PY src/agnosia/baselines/uwm.py sparsity=0.97 save.delta_path="$D/BL_uwm_s0970.pt"
[ -s "$D/BL_slug_vhd10.pt" ] || $HF_PY src/agnosia/baselines/slug.py save.delta_path="$D/BL_slug_vhd10.pt"
[ -s "$D/BL_sae_hai50.pt" ] || $HF_PY src/agnosia/baselines/sae_select.py save.path="$D/BL_sae_hai50.pt"
[ -s "$D/BL_leace.subspace.pt" ] || $HF_PY src/agnosia/baselines/leace_fit.py save.path="$D/BL_leace.subspace.pt"
[ -s "$D/BL_diffmean.subspace.pt" ] || $HF_PY src/agnosia/baselines/diffmean_fit.py save.path="$D/BL_diffmean.subspace.pt"

# 2. The original model through the Hugging Face pipeline (base): the budget reference, and its layer probes.
base_reference
layer_probes base "" mlp

# 3. Each baseline at its setting.
for c in safeclip uwm_s0970 slug_l0.06 sae_n32_a-0.5 leace_a0.5 diffmean_a0.5; do
  echo "### $c"
  margs=$(llava_hf_args $c)
  cond_eval $c llava-hf/llava-1.5-7b-hf "$margs" pope vhd probe mme ub
  budget_check $c
  vhd_score $c
  ub_score $c
  if [ $c = safeclip ]; then layer_probes $c "$margs"; else layer_probes $c "$margs" mlp; fi

  # capability benchmarks: the intervention written into a plain model dir (deleted after), scored with vLLM
  case $c in
    safeclip)      args="--vision-from $SAFECLIP" ;;
    uwm_s0970)     args="--delta $D/BL_uwm_s0970.pt --lam 1" ;;
    slug_l0.06)    args="--delta $D/BL_slug_vhd10.pt --lam 0.06" ;;
    leace_a0.5)    args="--token-affine $D/BL_leace.subspace.pt --token-alpha 0.5" ;;
    diffmean_a0.5) args="--token-affine $D/BL_diffmean.subspace.pt --token-alpha 0.5" ;;
    sae_n32_a-0.5) args="" ;;
  esac
  if [ $c = sae_n32_a-0.5 ]; then  # no weight form: Hugging Face generation with the clamp (--sae-path is relative to AGNOSIA_OUT)
    for b in $BENCHES; do
      [ -s "$OUT/bench/BR_${c}__${b}_metrics.csv" ] || $HF_PY src/agnosia/scripts/cap_eval_hf.py --cond $c --bench $b \
          --sae-path deltas/BL_sae_hai50.pt --sae-n-latents 32 --sae-alpha -0.5
    done
  else
    done_all=1; for b in $BENCHES; do [ -s "$OUT/bench/BR_${c}__${b}_metrics.csv" ] || done_all=0; done
    if [ $done_all = 0 ]; then
      M=$OUT/models/cap_$c
      [ -s "$M/config.json" ] || $SE_TRAIN_PY src/agnosia/safeeraser/export_model.py --out "$M" $args
      cap_suite $c "$M" --gpu-memory-utilization 0.35
      rm -rf "${M:?}"
    fi
  fi
done
echo "LLaVA-1.5 Hugging Face baselines done"
