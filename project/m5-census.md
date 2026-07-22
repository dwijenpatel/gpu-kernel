---
type: Report
title: M5 census — measured rooflines (base M5, 10-core GPU, 24GB)
description: Phase 1 overnight census results (2026-07-22, 3 rounds) — bandwidth by pattern/size, ALU ceilings, matmul/NA ceilings, SSD contention. Likely first public quantitative base-M5 GPU characterization.
tags: [project, census, m5, roofline, neural-accelerator]
timestamp: 2026-07-22T09:00:00Z
---

Data: `telemetry/census.csv` rounds 1-3, 2026-07-22 00:00-03:30,
unattended (burn-in discarded). GPU probes reproduce across rounds to
low single-digit %; SSD probes ±27%.

# Headline: the Neural Accelerators are real hardware

mx.matmul fp16 sustains **15.4 TFLOPS** (n=4096) vs an independently
measured fp16 shader-ALU ceiling of **4.24 TFLOPS** — 3.6× more than
the ALUs can do, proving a dedicated matrix datapath. On M4, Rigel
found no such datapath; **M5 is the generation Apple's GPU gained
real tensor units.** bf16 = fp16 (same path); fp32 rides it partially
(9.5 TFLOPS). Matches Apple's ~4× claim. Unknown still: quantized
input formats / fp8 reality (needs the metal-cpp probe).

# Rooflines (medians of 3 rounds)

Bandwidth (GB/s) by working set:

| size | read | write | copy | gather |
|---|---|---|---|---|
| 64MB | 91 | 90 | 105 | 17.3 |
| 256MB | 116 | 115 | 120 | 8.7 |
| 1GB | 120 | 85 | 122 | 7.3 |
| 3GB | 118 | 85 | 111 | 7.0 |

- **Peak achievable: ~120-122 GB/s** (79% of 153 spec) — the
  performance model's assumption measured exact.
- **Write asymmetry**: sustained writes cap ~85 GB/s at ≥1GB sets.
- **Random-gather floor: ~7 GB/s** — 17× under streaming; the
  physics behind the fine-grained-MoE kernel priority.

ALU (TFLOPS): fma fp32 3.45 / fp16 4.24 (only 1.23× — **no
double-rate fp16 ALU**); dependent-chain 0.66 → ILP ≈5× required.

Matmul (TFLOPS): mxmm fp32 9.5 / fp16 15.4 / bf16 15.4 at n=4096;
scaling 1024→4096: 6.8→15.4 (small GEMMs launch/shape-bound).
Reference simdgroup_matrix kernel (unoptimized): 1.66.

**Ridge point (fp16): ~128 FLOP/byte.**

# SSD / contention

seq 6.2 GB/s, rand(2MB) 8.8 alone; under GPU load: seq ~unchanged,
rand −23%; GPU copy +9% under SSD streaming. The flash-moe hard
serialization does **not** reproduce on base M5 at these intensities
— streaming-track outlook mildly improved; deeper probe (higher
intensities, real decode patterns) still owed.

# Consequences

1. Prefill kernels must target the NA path — 3.6× is free relative
   to any simdgroup design (P0 NA campaign confirmed).
2. MoE gather kernels must convert scattered expert reads into
   ≥MB-contiguous streams (7 vs 120 GB/s).
3. Write-heavy epilogues should batch/fuse (85 GB/s write ceiling).
4. Remaining census gap: NA quantized formats + fp8 (Xcode probe),
   SLC size mapping (finer size sweep), sustained-throttle curve.
