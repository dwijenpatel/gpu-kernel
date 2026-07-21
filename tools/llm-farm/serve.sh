#!/usr/bin/env bash
# Start the local LLM server (llama.cpp) for task farming.
# Usage:  ./serve.sh [big|smoke|/path/to/model.gguf]
# Env:    PORT (default 8090), CTX (default 32768)
set -euo pipefail

MODEL_ARG="${1:-big}"
case "$MODEL_ARG" in
  big)   MODEL="$HOME/models/qwen3-coder-next/Qwen3-Coder-Next-UD-Q4_K_XL.gguf" ;;
  fast)  MODEL="$HOME/models/qwen3.6-35b/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf" ;;
  lean)  MODEL="$HOME/models/qwen3.6-35b/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf" ;;
  day)   MODEL="$HOME/models/gpt-oss-20b/gpt-oss-20b-MXFP4.gguf" ;;
  smoke) MODEL="$HOME/models/smoke/Qwen3-0.6B-Q4_K_M.gguf" ;;
  *)     MODEL="$MODEL_ARG" ;;
esac

# Tier intent: day = daytime-safe (fits default GPU budget, laptop stays
# usable); fast = night/heavier (needs wired-limit bump - DEFERRED);
# big = research artifact only (see project/baseline-farm.md).

# "fast" (17.7GB in-RAM) needs the GPU wired limit raised once per boot:
#   sudo sysctl iogpu.wired_limit_mb=20480

[[ -f "$MODEL" ]] || { echo "model not found: $MODEL" >&2; exit 1; }

PORT="${PORT:-8090}"
HOST="${HOST:-127.0.0.1}"   # e.g. HOST=$(tailscale ip -4) for tailnet access
CTX="${CTX:-32768}"

# Notes for the 49.6GB "big" model on a 24GB machine:
# - mmap (default) is REQUIRED: weights page from SSD; macOS page cache
#   acts as the expert cache. Do NOT add --mlock.
# - All-GPU (-ngl 999 alone) OOMs Metal (~16GB wired budget vs 46GiB
#   weights) and the memory pressure can freeze the whole machine
#   (observed 2026-07-20). --n-cpu-moe keeps expert tensors
#   CPU-side/mmap'd (paged from SSD) while attention+shared layers run
#   on GPU — this IS the streaming baseline architecture.
# - Run "big" solo: no concurrent downloads or heavy jobs.
# - UNTESTED as of 2026-07-20: this config has not been run yet.
EXTRA_ARGS=()
if [[ "$MODEL_ARG" == "big" ]]; then
  EXTRA_ARGS+=(--n-cpu-moe 999 --parallel 1)
elif [[ "$MODEL_ARG" == "lean" ]]; then
  # Daytime-lean 35B: measured 2026-07-20 on base M5 — 19.1 tok/s decode,
  # ~5.7GiB server wired (fits DEFAULT GPU limit, no sysctl), 55% free.
  # --no-mmap is REQUIRED for the RAM saving: with mmap, the Metal
  # backend wires the whole weights file regardless of --n-cpu-moe
  # (measured: full 17.4GiB stayed wired). Without mmap, CPU-expert
  # layers are ordinary pageable memory.
  EXTRA_ARGS+=(--n-cpu-moe 32 --no-mmap)
elif [[ -n "${MOE_CPU:-}" ]]; then
  # Manual dial: MOE_CPU=<n> [NOMMAP=1]. NOTE: without NOMMAP=1 this
  # only moves compute to CPU (slower) and saves NO wired RAM.
  EXTRA_ARGS+=(--n-cpu-moe "$MOE_CPU")
  [[ -n "${NOMMAP:-}" ]] && EXTRA_ARGS+=(--no-mmap)
fi
exec llama-server \
  --model "$MODEL" \
  --host "$HOST" --port "$PORT" \
  --ctx-size "$CTX" \
  --n-gpu-layers 999 \
  --jinja \
  --cache-reuse 256 \
  "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
