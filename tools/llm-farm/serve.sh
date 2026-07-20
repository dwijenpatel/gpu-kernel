#!/usr/bin/env bash
# Start the local LLM server (llama.cpp) for task farming.
# Usage:  ./serve.sh [big|smoke|/path/to/model.gguf]
# Env:    PORT (default 8090), CTX (default 32768)
set -euo pipefail

MODEL_ARG="${1:-big}"
case "$MODEL_ARG" in
  big)   MODEL="$HOME/models/qwen3-coder-next/Qwen3-Coder-Next-UD-Q4_K_XL.gguf" ;;
  smoke) MODEL="$HOME/models/smoke/Qwen3-0.6B-Q4_K_M.gguf" ;;
  *)     MODEL="$MODEL_ARG" ;;
esac

[[ -f "$MODEL" ]] || { echo "model not found: $MODEL" >&2; exit 1; }

PORT="${PORT:-8090}"
CTX="${CTX:-32768}"

# Notes for the 49.6GB "big" model on a 24GB machine:
# - mmap (default) is REQUIRED: weights page from SSD; macOS page cache
#   acts as the expert cache. Do NOT add --mlock.
# - First tokens after a cold start are slow while the cache warms.
exec llama-server \
  --model "$MODEL" \
  --host 127.0.0.1 --port "$PORT" \
  --ctx-size "$CTX" \
  --n-gpu-layers 999 \
  --jinja \
  --cache-reuse 256
