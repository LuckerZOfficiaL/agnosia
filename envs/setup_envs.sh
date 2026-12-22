#!/usr/bin/env bash
# Create the environments with uv (https://docs.astral.sh/uv). Usage: bash envs/setup_envs.sh [DIR [NAME ...]]
# The environments go to DIR (default .venvs/): by default edit_a, edit_b, eval, each with this package in editable mode.
# The baselines and attacks need two more, created on request:
#   bash envs/setup_envs.sh .venvs hf_legacy safeeraser_train
set -euo pipefail
cd "$(dirname "$0")/.."
DIR=${1:-.venvs}
shift $(( $# > 0 ? 1 : 0 ))
NAMES=${*:-edit_a edit_b eval}
for name in $NAMES; do
  V=$DIR/$name
  [ -x "$V/bin/python" ] || uv venv "$V" --python 3.11
  if [ "$name" != eval ]; then  # CUDA 12.8 builds of torch (needed for recent GPUs)
    uv pip install --python "$V/bin/python" torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
  fi
  uv pip install --python "$V/bin/python" -r "envs/$name.txt"
  if [ "$name" = safeeraser_train ]; then  # runs the official trainer and export_model.py as scripts only
    "$V/bin/python" -c "import torch, transformers, peft; print('$name: torch', torch.__version__, 'transformers', transformers.__version__)"
    continue
  fi
  uv pip install --python "$V/bin/python" --no-deps -e .
  "$V/bin/python" -c "import torch, transformers, agnosia; print('$name: torch', torch.__version__, 'transformers', transformers.__version__)"
done
