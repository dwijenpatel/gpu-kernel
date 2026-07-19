---
type: Concept
title: Subproblem 4 — Specialized units and reduced precision
description: Tensor cores, matrix intrinsics, and low-precision number formats — where modern GPU FLOPS actually live, and what it costs to use them.
tags: [subproblems, tensor-cores, quantization]
timestamp: 2026-07-19T00:00:00Z
---

# The problem

On modern GPUs, the ordinary arithmetic units are a sideshow. The
headline FLOPS live in dedicated matrix-multiply hardware, usable only
through special instructions with rigid data-layout requirements, and
only at reduced numeric precision. Exploiting them — and managing the
precision loss — is its own discipline.

# Tensor cores

A **tensor core** (NVIDIA's term; introduced 2017) is a hardware unit
that computes a small fixed-size matrix multiply-accumulate — think
D = A×B + C for 16×16-ish fragments — in one instruction, instead of
hundreds of scalar multiply-adds. The H100's tensor cores deliver ~989
TFLOPS at 16-bit precision vs. ~67 TFLOPS from its regular FP32 units:
**~15× of the chip's compute is locked behind them**. Every serious ML
kernel — GEMM, convolution, attention — must use them or forfeit that
factor.

The costs:

- **Warp-cooperative programming**: a single tensor-core instruction
  (`mma` in CUDA's PTX assembly) is issued by an entire warp, with each
  thread holding prescribed fragments of A/B in prescribed registers.
  You program the warp as a unit, not threads individually.
- **Layout tyranny**: operands must be arranged in exact interleaved
  patterns; most of a modern GEMM kernel's code is choreography moving
  tiles from device memory through shared memory into those patterns
  (see [memory access](/subproblems/memory-access.md)).
- **Feeding difficulty**: at ~1 PFLOP/s, per the
  [roofline](/foundations/performance-model.md), you need ~295 FLOPs
  per byte fetched — only aggressively tiled kernels qualify.

Apple's counterpart: **simdgroup_matrix** operations in Metal — same
idea (a simdgroup cooperatively multiplies 8×8 fragments), far smaller
speedup factor, and much less public documentation. (Apple's "AMX"
matrix unit is attached to the *CPU*, and the Neural Engine is a
separate fixed-function accelerator not programmable from Metal —
disentangled in [Apple Silicon](/platforms/apple-silicon.md).)

# Reduced precision

Number formats, from most to least bits:

| Format | Bits | Range/precision character | Typical use |
|---|---|---|---|
| FP32 | 32 | The traditional default | Legacy training, accumulators |
| TF32 | 19 | FP32 range, 10-bit mantissa | Transparent tensor-core FP32 |
| FP16 | 16 | Small range, decent precision | Training/inference |
| BF16 | 16 | FP32 range, crude precision | The training workhorse |
| FP8 | 8 | Two variants (E4M3/E5M2) | Hopper+ training/inference |
| INT8 / INT4 | 8/4 | Integers with a scale factor | Quantized inference |

Two independent motives:

1. **Compute**: tensor-core throughput roughly doubles per halving of
   bit-width (FP8 ≈ 2× BF16 FLOPS).
2. **Memory**: half the bits = half the bytes = 2× effective bandwidth
   and capacity. For [memory-bound
   inference](/model-serving/inference-anatomy.md), this is the whole
   game: **quantization** (storing weights in fewer bits, e.g. INT4,
   with per-group scale factors to recover accuracy) nearly quadruples
   token throughput vs. FP16 *regardless of compute*, because decode
   speed = bandwidth ÷ model bytes.

The kernel-level catch: quantized weights must be **dequantized**
(multiplied back out by their scale factors) on the fly, inside the
kernel, in the shadow of the memory loads. A weight-only-quantized GEMM
(e.g. the Marlin kernel: INT4 weights, FP16 activations) interleaves
load → dequantize → tensor-core-multiply so tightly that the extra math
is free. Writing these **mixed-precision kernels** is currently one of
the highest-demand kernel-engineering skills — and their
availability/quality on Apple Silicon is a key question for
[the next phase](/next-steps.md).

# Numerical care

Reduced precision moves rounding error from negligible to
design-relevant. Standard practice: multiply in FP16/FP8 but
**accumulate in FP32** (tensor cores support this natively), keep
numerically sensitive steps like softmax and layer-norm in higher
precision, and validate kernels against a high-precision reference —
correctness for kernel authors is statistical (error bounds), not
bit-exactness.
