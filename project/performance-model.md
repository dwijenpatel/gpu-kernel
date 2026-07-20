---
type: Concept
title: Performance model — happy-path speedup estimates (pre-census)
description: Modeled per-kernel-family and E2E speedup estimates for streamed Qwen3-Coder-Next-80B on base M5/24GB; assumptions explicit, to be falsified by the Phase 1-2 census and audit.
tags: [project, estimates, m5, streaming]
timestamp: 2026-07-19T00:00:00Z
---

Status: **modeled estimates, not measurements.** Every figure below is
a Phase 1-2 verification target per the [design](/project/design.md).
Workload: Qwen3-Coder-Next 80B-A3B, Q4 (~49GB), flash-moe-style SSD
streaming, base M5 MacBook Pro (24GB RAM, 512GB SSD, 153GB/s spec /
~120GB/s assumed achievable).

# Per-kernel-family (happy path)

| Family | Today | After | Speedup |
|---|---|---|---|
| MoE quantized GEMV (RAM-resident) | 25-45% MBU | 60-70% MBU | ~1.6-2.4× |
| Expert-miss path (SSD→GPU) | ~3.5GB/s, hit ~55-65% | ~4.5-5GB/s, hit ~78-85% (policy + prefetch + cold-expert Q3) | ~1.5-2.5× |
| Decode attention + KV quant | fp16 KV | q8/q4 KV, fused | 1.3-1.8× short ctx; 2-3× at 100k+ |
| NA prefill GEMM (cooperative_tensor) | unused by llama.cpp | grouped-expert NA GEMM | 3-5× vs non-NA; 1.2-1.5× vs MLX-NA |
| Prefill attention | MLX/llama.cpp | fused, NA-assisted | 1.5-2.5× |
| Epilogue fusion | unfused dispatch tail | fused | 1.1-1.3× E2E decode |

# E2E decode model

Per-token time = RAM reads + SSD misses, **serial** (flash-moe finding:
SSD DMA and GPU compute share the memory controller; no overlap).
Active weight reads ≈ 1.6GB/token.

| | Hit rate | GPU | SSD | Total | tok/s |
|---|---|---|---|---|---|
| Baseline (flash-moe-class) | 55-65% | ~30ms @45% MBU | 95-125ms | 125-155ms | ~5-8 |
| Happy path | 78-85% | ~20ms @65% MBU | 32-47ms | 52-67ms | ~15-19 |

Decode speedup ~2-2.5× (vs good streaming baseline); ~3-4× vs naive
mmap. Asymptote note: at 100% hit rate the bandwidth ceiling is ~40-50
tok/s; ~10ms/token of SSD time is physics, not kernels.

# E2E TTFT model (32k prompt)

Prefill touches all experts (~47GB streamed once) + ~197 TFLOPs active
compute (2 × 3B × 32k).

| | Streaming | Compute | ×overhead | TTFT |
|---|---|---|---|---|
| Baseline (non-NA) | ~13s | ~56s @3.5 eff TFLOPS | 1.2 | ~80-90s |
| Happy path (NA) | ~10s | ~16s @12 eff TFLOPS | 1.1 | ~28-32s |

TTFT speedup ~2.5-4×. At 128k ctx: ~5-6min → ~1.5-2min.

# Net effect

Overnight (8h): ~170k tokens today → ~460k happy-path, each task
starting ~3× sooner.

# Fast tier: Qwen3.6-35B-A3B Q4_K_S (in-RAM, no streaming)

Active reads ≈ 1.8GB/token; spec ceiling ~85 tok/s, realistic ~65-70.
Baseline already ~50% MBU (community M4 Pro data scaled to M5).

| Metric | Today | Happy path | Speedup |
|---|---|---|---|
| Decode | ~35-45 tok/s | ~50-60 tok/s (70-75% MBU) | ~1.3-1.6× |
| TTFT 32k (vs llama.cpp non-NA) | baseline | NA cooperative_tensor | ~2-4× |
| E2E agentic task | — | — | ~1.5-2× |

Upside wedges outside kernel scope: MTP/speculative decoding (~1.5-2×
more on code, harness-level); census may lower the M5 baseline.
Portfolio takeaway: kernel value concentrates in the streamed deep
tier and prefill; in-RAM decode is the smaller, safer win.

# Top uncertainties (census/audit line items)

1. Expert-routing skew → achievable cache hit rate. Measure: log
   router decisions over real coding traces (Phase 2).
2. NA effective TFLOPS on quantized inputs (M4's fp8 was emulated per
   Rigel; M5 unknown). Measure: Phase 1 census.
3. Actual SSD sustained random-read under GPU load. Measure: Phase 1
   census.
