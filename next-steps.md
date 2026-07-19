---
type: Roadmap
title: Next phase — the state of GPU kernel programming on Apple Silicon
description: Planned investigation into how optimized the Apple Silicon kernel ecosystem actually is and where the improvement opportunities lie.
tags: [roadmap, apple, metal]
timestamp: 2026-07-19T00:00:00Z
---

# Premise

From the [NVIDIA vs. Apple comparison](/platforms/nvidia-vs-apple.md):
NVIDIA software sits within a few percent of its hardware's limits;
Apple's almost certainly does not, and far fewer people are measuring.
The next phase maps that gap empirically and identifies where
improvement effort would pay.

# Questions to answer

1. **Roofline census** — For each M-series chip of interest: what are
   the real (measured, not marketing) peak bandwidth and
   simdgroup_matrix throughput? Community sources (e.g.
   metal-benchmarks) vs. our own microbenchmarks.
2. **Kernel-family audit** — For the families that
   [dominate serving](/model-serving/where-kernels-matter.md), what
   exists on Metal and at what fraction of roofline?
   - GEMM: MPS vs. MLX vs. hand-rolled MSL.
   - Attention: MLX fast-attention, llama.cpp, metal-flash-attention;
     prefill vs. decode shapes.
   - Quantized GEMV/GEMM (the local-inference workhorse): llama.cpp
     quant kernels vs. MLX quants — MBU achieved during real decode.
3. **Stack-level comparison** — Same model (e.g. an 8B at 4-bit) run
   via llama.cpp, MLX, and PyTorch-MPS: tokens/sec decode, TTFT
   prefill, where each stack loses its time (profile-backed).
4. **Gap taxonomy** — Which shortfalls are *hardware* (no TMA
   equivalent, no FP8), which are *software-maturity* (missing
   kernels, unfused ops, poor shapes), and which are *knowledge*
   (undocumented ISA behavior nobody has tuned around)? Only the last
   two are opportunities.
5. **Tooling reality check** — How far do Xcode GPU capture +
   Instruments actually get for ML-kernel optimization loops; what do
   practitioners use instead (counters, timing harnesses)?

# Candidate opportunity areas (hypotheses to test)

- Decode-shape attention and quantized-GEMV MBU on M-series (is
  anyone at >80% of bandwidth?).
- Prefill: whether simdgroup_matrix GEMMs are leaving large factors on
  the table vs. measured compute roofline.
- Fusion coverage in MLX's graph (norms/rotary/sampling epilogues).
- KV-cache quantization kernels on Metal.
- A Triton→Metal path (absence noted in
  [portability layers](/platforms/portability-layers.md)) — size of
  the prize if research kernels became portable to Mac.

# Working method

Mirror this bundle's standard: every claim measured or cited; findings
land as new OKF concepts under a future `apple-deep-dive/` directory,
with microbenchmark code checked into the repo alongside.
