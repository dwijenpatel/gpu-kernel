---
type: Concept
title: NVIDIA / CUDA — the incumbent platform
description: The CUDA stack, its hardware line, the library and tooling ecosystem, and why it dominates ML kernel work.
tags: [platforms, nvidia, cuda]
timestamp: 2026-07-19T00:00:00Z
---

# The stack

**CUDA** (2007) is NVIDIA's proprietary GPU computing platform: a C++
dialect, compiler (`nvcc`), runtime, libraries, and profilers. A kernel
compiles to **PTX** (a stable virtual assembly language) which the
driver translates to **SASS** (the actual per-generation machine code).
PTX's stability is quietly load-bearing: binaries ship today and run on
GPUs released years later — and experts drop to inline PTX or inspect
SASS when tuning.

Hardware generations (each adds kernel-visible features): Volta 2017
(tensor cores), Ampere 2020 (`cp.async`, BF16), **Hopper** 2022 (H100:
TMA, warp specialization, FP8, thread-block clusters), **Blackwell**
2024 (B200, FP4). Datacenter parts use HBM at 3.35–8 TB/s; consumer
GeForce parts share the programming model at lower bandwidth — one
model from laptop to supercomputer.

# Why it dominates

1. **Libraries** — cuBLAS/cuDNN (closed, near-peak), **CUTLASS** (open
   C++ template GEMM/attention toolkit — the de facto textbook of
   modern kernel technique), cuB/Thrust, NCCL (the multi-GPU
   communication standard), TensorRT-LLM, plus FlashAttention, vLLM,
   Marlin — essentially all frontier kernel research ships CUDA-first.
2. **Tooling** — the profilers are the moat's underrated half:
   **Nsight Compute** dissects a single kernel (achieved bandwidth,
   tensor-core utilization, stall reasons, roofline placement per
   line); **Nsight Systems** shows the whole-program timeline. The
   optimization loop — measure, hypothesize, edit, re-measure — runs
   in minutes.
3. **Documentation & community** — 18 years of docs, forums, blog
   posts, GTC talks, Stack Overflow answers; every technique in
   [subproblems](/subproblems/index.md) has worked CUDA examples
   public.
4. **Install base** — researchers publish CUDA because reviewers run
   NVIDIA; industry buys NVIDIA because the research runs there. The
   flywheel is the moat.

# What kernel work looks like here

Raw CUDA C++ for full control; CUTLASS/CuTe templates for
production-grade GEMM-shaped work; [Triton](/platforms/portability-layers.md)
for research velocity; inline PTX for the last 10%. The craft ceiling
is the highest of any platform — Hopper-era flagship kernels
(FlashAttention-3) orchestrate producer/consumer warps, TMA, and FP8
simultaneously and still get beaten months later by better
choreography.

The practical meaning for this bundle: NVIDIA defines *state of the
art* — the baseline every other platform, including
[Apple Silicon](/platforms/apple-silicon.md), is measured against (see
[comparison](/platforms/nvidia-vs-apple.md)).
