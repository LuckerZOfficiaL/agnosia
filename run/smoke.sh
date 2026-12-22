#!/usr/bin/env bash
# Installation check (a few minutes on one GPU): step 1 and step 2 on LLaVA-1.5 with two concepts, a small image
# pool and two conjugate-gradient iterations, the export, and a handful of POPE questions and VHD11K captions with the judge.
# The numbers mean nothing; the run must only finish. Outputs go to a temporary directory.
#   EDIT_PY=.venvs/edit_a/bin/python EVAL_PY=.venvs/eval/bin/python bash run/smoke.sh
set -euo pipefail
cd "$(dirname "$0")/.."
EDIT_PY=${EDIT_PY:?python of edit environment A}
EVAL_PY=${EVAL_PY:?python of the evaluation environment}
OUT=$(mktemp -d)
POOL="targets=[knife,gun] data.max_preserve=40 +data.extra_preserve=8"
$EDIT_PY src/agnosia/scripts/step1.py model=llava15 readout=native $POOL cg.max_iter=2 save.delta_path=$OUT/step1.pt
$EDIT_PY src/agnosia/scripts/step2.py model=llava15 blocks.start=20 $POOL base.delta_path=$OUT/step1.pt base.scale_lambda=30 \
  save.delta_path=$OUT/step2.pt
$EDIT_PY src/agnosia/scripts/export.py llava15 $OUT/step2.pt 1 $OUT/model
$EVAL_PY src/agnosia/scripts/vlm_eval.py --family llava15 --model $OUT/model --cond smoke --task pope --limit 64 --out-root $OUT
$EVAL_PY src/agnosia/scripts/vlm_eval.py --family llava15 --model $OUT/model --cond smoke --task vhd --limit 16 --out-root $OUT
$EDIT_PY src/agnosia/scripts/judge_captions.py "inputs=[$OUT/captions/BR_smoke__vhd.csv]"
head -3 $OUT/captions/BR_smoke__vhd.csv
echo "smoke test passed (outputs in $OUT)"
