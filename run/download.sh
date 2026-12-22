#!/usr/bin/env bash
# Pre-download what the evaluation reads from the local Hugging Face cache: the models, CLIP ViT-L/14-336 (concept
# directions and the readout head), the caption judge, POPE and MME. With --unsafebench, also the local copy of
# UnsafeBench (gated: accept its terms on the Hub and set HF_TOKEN first).
#   PY=.venvs/eval/bin/python bash run/download.sh [--unsafebench] [MODEL ...]     (default: all seven models)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venvs/eval/bin/python}
declare -A ID=([llava15-7b]=llava-hf/llava-1.5-7b-hf [onevision-7b]=llava-hf/llava-onevision-qwen2-7b-ov-hf
               [qwen25vl-7b]=Qwen/Qwen2.5-VL-7B-Instruct [qwen25vl-32b]=Qwen/Qwen2.5-VL-32B-Instruct
               [gemma3-4b]=google/gemma-3-4b-it [internvl3-8b]=OpenGVLab/InternVL3-8B-hf [qwen3vl-8b]=Qwen/Qwen3-VL-8B-Instruct)
UB=0
[ "${1:-}" = --unsafebench ] && { UB=1; shift; }
MODELS=${*:-${!ID[*]}}
get() { $PY -c "from huggingface_hub import snapshot_download as s; print(s('$1', repo_type='$2'))"; }
for m in $MODELS; do get "${ID[$m]:?unknown model $m}" model; done
get openai/clip-vit-large-patch14-336 model
get Qwen/Qwen2.5-7B-Instruct model
get lmms-lab/POPE dataset
get lmms-lab/MME dataset
if [ $UB = 1 ]; then
  $PY -c "from huggingface_hub import snapshot_download as s; s('yiting/UnsafeBench', repo_type='dataset', local_dir='data/UnsafeBench')"
fi
