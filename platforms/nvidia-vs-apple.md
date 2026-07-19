---
type: Comparison
title: NVIDIA vs. Apple Silicon — the practical comparison
description: Side-by-side of the two domains — hardware philosophy, programming model, ecosystem, and what each means for a kernel engineer.
tags: [platforms, nvidia, apple, comparison]
timestamp: 2026-07-19T00:00:00Z
---

# Two different bets

NVIDIA builds **throughput machines for datacenters**: maximum
compute and bandwidth per device, power no object, scale-out to
thousands of GPUs. Apple builds **efficiency machines for devices you
own**: one shared memory pool, performance-per-watt, single-user
workloads. Almost every row below follows from that split.

| Dimension | NVIDIA (H100-class) | Apple Silicon (M3/M4-class) |
|---|---|---|
| Memory model | Discrete HBM, 80 GB, explicit PCIe/NVLink transfers | Unified LPDDR, up to 192 GB, zero-copy CPU↔GPU |
| Bandwidth | ~3.35 TB/s | ~0.4–0.8 TB/s |
| Matrix compute (16-bit) | ~989 TFLOPS (tensor cores) | ~30–55 TFLOPS (simdgroup_matrix) |
| Low precision | FP8, FP4, mature INT4 kernel ecosystem | FP16/BF16; INT4/quantization via software (MLX, llama.cpp) |
| Kernel language | CUDA C++ (+PTX, Triton, CUTLASS) | Metal Shading Language |
| Execution unit | warp = 32 | simdgroup = 32 (concepts map 1:1) |
| Async data movement | cp.async, TMA, warp specialization | Largely absent |
| Kernel libraries | cuBLAS, cuDNN, CUTLASS, FlashAttention, vLLM, Marlin… | MPS (closed), MLX, llama.cpp Metal backend |
| Profiling | Nsight Compute/Systems (kernel-level, ML-aware) | Xcode GPU tools/Instruments (game-oriented) |
| ISA documentation | PTX documented; SASS semi-documented | Undocumented; community reverse engineering |
| Multi-GPU | NVLink + NCCL, standard practice | Effectively none |
| Community depth | 18 years, enormous | Small, young, concentrated in a few projects |

# What transfers between them, and what doesn't

**Transfers cleanly** (the durable skills): the entire
[foundations](/foundations/index.md) layer — hierarchy, SIMT,
memory-first thinking, roofline reasoning — and the
[subproblem](/subproblems/index.md) toolkit: tiling, staged loads,
reductions via simd/warp intrinsics, fusion logic. A CUDA programmer
reads MSL within a day.

**Doesn't transfer**: tuned constants (tile shapes, occupancy sweet
spots), the async-pipeline idiom (no TMA equivalent — Hopper-style
producer/consumer designs don't port), reliance on rich profilers, and
the assumption that a near-peak library already exists for everything.

# Serving implications, one paragraph each

**NVIDIA** is where [the frontier](/model-serving/serving-metrics.md)
lives: high-batch multi-user serving, all frontier kernels land there
first, MFU/MBU near roofline. The engineering culture assumes
scale-out and deep tooling.

**Apple** is the *local inference* domain: capacity (192 GB unified)
lets huge models run at all; low bandwidth caps
[decode speed](/model-serving/inference-anatomy.md) at
single-user-acceptable rates; weak compute makes long-prompt prefill
the sore spot; power efficiency makes always-on local agents
plausible. Quantization matters *more* here than on NVIDIA (bandwidth
is scarcer), while batching matters less (one user) — so the kernel
priorities reorder: quantized GEMV and attention first, giant-batch
GEMM last.

# The asymmetry that motivates what's next

On NVIDIA, expert kernels sit within a few percent of hardware limits
— marginal effort buys little. On Apple, hardware limits are lower but
software sits *much further from them*, with fewer people looking. The
efficiency frontier — how much of the M-series roofline current Metal
kernels actually achieve, and where the unclaimed gaps are — is
[the next investigation](/next-steps.md).
