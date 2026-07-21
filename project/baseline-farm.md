---
type: Concept
title: Baseline farm — local Qwen3-Coder-Next serving with telemetry
description: The Phase-0 rig that serves Qwen3-Coder-Next-80B locally (llama.cpp, mmap-streamed from SSD) for farming coding tasks and capturing baseline telemetry.
tags: [project, tooling, telemetry, baseline]
timestamp: 2026-07-20T00:00:00Z
---

# Purpose

Dual-use Phase-0 deliverable per the [design](/project/design.md):

1. **Utility now** — farm small/medium coding tasks from Claude Code
   (or any session) to a local near-frontier coder model.
2. **Baseline record** — every request logs the "before" numbers
   (TTFT, tok/s, cache hits) that the kernel project must beat; this
   telemetry becomes Phase-2 audit input and, later, the A/B evidence
   for kernel wins on real workloads.

# Components

| Piece | Path | Role |
|---|---|---|
| Server launcher | `tools/llm-farm/serve.sh [big\|fast\|smoke\|path]` | llama-server on 127.0.0.1:8090; `big` = Qwen3-Coder-Next-UD-Q4_K_XL (49.6GB, mmap-streamed, deep tier), `fast` = Qwen3.6-35B-A3B-UD-IQ4_XS (17.7GB, in-RAM daily driver, 73.4% SWE-bench), `smoke` = Qwen3-0.6B for pipeline tests |
| Task client | `tools/llm-farm/farm.py` | Submits a task (arg/file/stdin), prints the answer, appends one JSON line to the telemetry log |
| Telemetry log | `telemetry/farm.jsonl` | Append-only; one record per request |
| Models | `~/models/qwen3-coder-next/`, `~/models/qwen3.6-35b/`, `~/models/smoke/` | GGUF weights (not in repo) |

# Telemetry schema (per record)

`ts, tag, model, wall_s, ttft_ms` (= prefill time), `prefill_tps,
gen_tps, tokens{cached_in, in, out}, timings_raw` (full llama-server
timings object), `hw{chip, mem_gb, os}`.

# Usage

```bash
tools/llm-farm/serve.sh big &        # start (slow first load: 49.6GB pages from SSD)
python3 tools/llm-farm/farm.py --tag <task-label> "prompt"   # or --file task.md
```

# Tiers

- **lean** (daytime 35B): same model as fast, `--n-cpu-moe 32 --no-mmap`
  — measured 19.1 tok/s decode, ~5.7GiB server wired (no sysctl needed),
  55% system free. Key finding: with mmap, Metal wires the ENTIRE
  weights file regardless of --n-cpu-moe; --no-mmap is what makes
  CPU-expert layers pageable. Speed dial measured on base M5:
  N=0 32.6 tok/s (17.4GiB wired) / N=16 28.3 / N=32 20.7 (both still
  fully wired w/ mmap) / N=32+no-mmap 19.1 (5.7GiB wired).

- **day** (daytime-safe): gpt-oss-20b MXFP4 (12GB) — fits the default
  GPU budget, no sysctl. First measured baseline on base M5 (2026-07-20,
  119-tok prompt): TTFT 678ms, prefill 175 tok/s, decode 41.0 tok/s;
  15G wired / 17% free while serving. Laptop stays usable.

- **fast** (default choice): Qwen3.6-35B-A3B — scores higher on
  SWE-bench Verified (73.4%) than the 80B (~70%) at 40% the size;
  in-RAM. Measured on base M5 (2026-07-20, wired_limit=19456, CTX=16384):
  decode 32.6 tok/s, prefill 96.8 tok/s, TTFT 723ms (70-tok prompt);
  20G wired / 5% free while serving - edge of daytime comfort, prefer
  `day` tier during heavy laptop use. Needs one-per-boot
  `sudo sysctl iogpu.wired_limit_mb=19456`.
- **big** (research artifact, NOT a routine tier): Coder-Next-80B
  streamed. Its role is the project's flagship optimization target —
  the only in-hand model that exercises expert streaming (>RAM) and
  512-expert fine-grained MoE decode. Single-digit tok/s and heavy
  memory pressure pre-optimization: run solo, deliberately, for
  baseline measurement or rare deep tasks — not for day-to-day
  farming. It becomes a genuine daily tool only if/when the kernel
  project hits its ≥10 tok/s criterion.
- The two tiers form the standing in-RAM vs. streamed telemetry
  contrast pair in `telemetry/farm.jsonl`.

# Remote access (tailnet)

The server is published to the user's tailnet via `tailscale serve`
(HTTPS proxy onto loopback; verified 2026-07-20):
`https://dwijens-macbook-pro-3.tailc07d8e.ts.net` → localhost:8090.
Other tailnet devices use `.../v1` as an OpenAI-compatible base URL.
Disable: `tailscale serve --https=443 off`. llama-server itself stays
bound to 127.0.0.1 (serve.sh `HOST` env exists for direct binds).
Remote requests share the same GPU/memory budget and log to the same
telemetry.

# RAM-vs-speed dial (35B, no-mmap, measured 2026-07-20)

Server wired RAM is linear in N (expert layers on CPU): ~17.4GiB at
N=0 falling ~0.36GiB/layer to a ~2.9GiB floor at N>=40 (attention+
shared+KV). Decode falls ~0.4-0.5 tok/s per layer, no cliffs: N=0
32.6 tok/s / N=8 26.7 / N=32 ~19-21 / N>=40 ~10. TTFT degrades from
0.7s (N=0) to ~4s (N=40+). Mid-range single-shot points showed +-25%
scatter (thermal/warmup) — re-measure with the harness A/B tournament
before relying on fine distinctions. Pick by RAM budget: N=8
"fast-minus" (14.3GiB), N=32 = lean tier (5.7GiB, no sysctl), N=40+
"barely-there" (~3GiB).

# no-mmap idle-swap caveat (observed 2026-07-20)

With no-mmap tiers (lean), CPU-expert weights are anonymous memory:
during idle periods macOS compresses/swaps them (observed: 12.4GiB
compressor, 8.3GB swap after idle) — first request after idling
stalls on swap-in, and it costs real SSD writes. mmap tiers drop
pages cleanly instead. Rule: lean is for active sessions; don't keep
any server loaded when idle for hours (reload is ~10s).

# Constraints & notes

- The 80B model exceeds RAM (49.6GB vs 24GB): llama.cpp **mmap** pages
  experts from SSD on demand; macOS page cache = expert cache. Never
  use `--mlock`. Cold-start and cache-cold requests are much slower
  than warm ones — telemetry deliberately captures both.
- Expect single-digit gen tok/s on the big model pre-optimization;
  that is the point (baseline). The smoke model validates the pipeline
  at ~180 tok/s.
- This llama.cpp mmap path is the *naive* streaming baseline; the
  flash-moe-style engine with explicit expert caching is a later
  deliverable ([performance model](/project/performance-model.md)).

# Citations

[1] [unsloth/Qwen3-Coder-Next-GGUF](https://huggingface.co/unsloth/Qwen3-Coder-Next-GGUF) — model weights (UD-Q4_K_XL).
