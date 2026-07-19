---
type: Concept
title: Apple Silicon / Metal — the unified-memory challenger
description: The M-series GPU, Metal programming model, the MPS/MLX software layers, and what is genuinely different about kernel work on a Mac.
tags: [platforms, apple, metal, mlx]
timestamp: 2026-07-19T00:00:00Z
---

# The hardware

Apple's **M-series** chips (M1 2020 → M4 2024) are **SoCs** (systems on
chip): CPU, GPU, and memory controllers on one die, sharing one pool of
LPDDR RAM — **unified memory**. Key numbers vs. the
[NVIDIA](/platforms/nvidia-cuda.md) world:

| | M4 Max | M2/M3 Ultra | H100 SXM |
|---|---|---|---|
| Memory bandwidth | ~546 GB/s | ~800 GB/s | ~3,350 GB/s |
| Memory capacity | up to 128 GB | up to 192 GB | 80 GB |
| GPU compute (FP16, approx.) | ~30 TFLOPS | ~50–55 TFLOPS | ~989 TFLOPS |
| Power | ~40–60 W package | ~100–200 W | 700 W |

The profile: **~1/6 the bandwidth, ~1/20–1/30 the matrix compute, but
more memory capacity than an H100 and ~10× less power.** Per the
[decode arithmetic](/model-serving/inference-anatomy.md), bandwidth ÷
model bytes says a Mac generates tokens at a genuinely usable rate for
models that fit — and very large models fit that don't fit one H100.
That is the Mac's serving niche: single-user, capacity-heavy,
power-cheap local inference. Prefill (compute-bound) is where it hurts
most — long-prompt TTFT is the characteristic Mac weakness.

One disambiguation: the M-series also carries the **ANE** (Apple Neural
Engine), a fixed-function ML accelerator reachable only through the
closed Core ML compiler — *not programmable as kernels*, and separate
from the CPU's AMX matrix unit. GPU kernel work on Mac means **Metal**.

# The programming model

**Metal** (2014) is Apple's graphics+compute API; kernels are written
in **MSL** (Metal Shading Language, a C++14 dialect). The
[hierarchy maps 1:1](/foundations/execution-model.md): thread →
**simdgroup** (32, with shuffle/reduce intrinsics) → **threadgroup**
(with ~32 KB threadgroup memory and barriers) → grid. Matrix hardware
is exposed as `simdgroup_matrix` 8×8 fragment ops — same idea as tensor
cores, much lower ratio to scalar throughput. The host side is
Objective-C/Swift/C++ (`metal-cpp`): command queues, command buffers,
pipeline states — more boilerplate than a CUDA launch but the same
concepts. Unified memory removes the entire copy-management layer:
`newBufferWithBytesNoCopy` wraps CPU memory zero-copy.

M3/M4 GPUs added **dynamic caching** (hardware-managed
register/threadgroup-memory allocation, per
[occupancy](/subproblems/occupancy-and-latency-hiding.md)) and
hardware ray tracing; there is no TMA/`cp.async` equivalent, no FP8,
and no NCCL-style multi-GPU story (Ultra chips are two dies fused
behind one address space instead).

# The software layers (know which one you're in)

1. **MPS / MPSGraph** (Metal Performance Shaders) — Apple's closed
   kernel library (GEMM, convolution, attention primitives). What
   PyTorch's `mps` backend calls; coverage gaps historically forced
   CPU fallbacks.
2. **MLX** (Apple ML research, 2023, open source) — a
   NumPy/PyTorch-like array framework built *for* unified memory, lazy
   evaluation, its own Metal kernels (including fused attention and
   quantized matmuls), and a custom-kernel extension path. The most
   active locus of Mac kernel engineering today.
3. **llama.cpp / ggml** — the pragmatic local-inference engine; its
   hand-written Metal backend (quantized GEMV kernels especially) is
   the de facto performance baseline the community measures against.
4. **Core ML** — the closed deploy-to-ANE/GPU compiler; not a kernel
   surface.

# What's different about the craft here

Same [subproblems](/subproblems/index.md) — tiling, coalescing-style
access (the LPDDR memory system still rewards contiguity), occupancy,
simdgroup matrix ops, fusion. Different conditions: documentation is
thin (no public ISA, register counts, or SASS-equivalent; the community
reverse-engineers — e.g. Philip Turner's metal-benchmarks), profiling
via Xcode's Metal debugger/Instruments is aimed at game developers more
than ML, and the library ecosystem is years younger with far fewer
specialists. Meaning: **the gap between naive and expert kernels is
wide open on this platform** — the premise of
[the next phase](/next-steps.md).
