---
type: Concept
title: Subproblem 6 — Kernel fusion and launch economics
description: Why sequences of small kernels waste a GPU, how fusion eliminates memory round-trips, and FlashAttention as the flagship example.
tags: [subproblems, fusion]
timestamp: 2026-07-19T00:00:00Z
---

# The problem

A model is a *sequence* of operations, and the naive execution — one
kernel per operation — pays two taxes at every boundary:

1. **Memory round-trips**: each kernel reads its inputs from device
   memory and writes its outputs back. Intermediate results bounce
   through the slowest level of the
   [hierarchy](/foundations/memory-hierarchy.md) even when they're
   consumed immediately by the next op.
2. **Launch overhead**: each launch costs ~5–30 microseconds of
   CPU-side work and scheduling. For a kernel that runs 10 µs, overhead
   is half the wall clock. Small-batch LLM inference — thousands of
   tiny per-layer kernels per generated token — lives in this regime.

# Fusion

**Kernel fusion** = combining several logical operations into one
kernel so intermediates stay in registers or shared memory.

Trivial example: `y = relu(x + b)` as two kernels moves ~4 bytes/elem
× 4 trips; fused, one read and one write. The add and relu are
[memory-bound](/foundations/performance-model.md) (intensity ≈ 0.1), so
halving the traffic ≈ 2× speedup, arithmetic unchanged. The standard
easy case is fusing **elementwise epilogues** (bias, activation,
residual add) onto the tail of a GEMM — supported as options in every
GEMM library.

Hard fusion — through operations that *reduce* across a dimension
(softmax, norms) — requires restructuring the algorithm, because a
reduction wants all values before any output. Which brings us to:

# FlashAttention, the flagship

**Attention** (the transformer's core mixing step) computes, for
matrices Q, K, V of shape N×d (N = sequence length, d ≈ 64–128):
`softmax(Q·Kᵀ)·V` — where **softmax** normalizes each row of scores
into weights summing to 1. Done naively, the N×N score matrix is
materialized to device memory: for N = 8192 that's 256 MB (fp32) of
write-then-reread per attention head, at intensity far below the ridge.
Attention was "memory-bound and quadratic" — as sequence lengths grew,
it dominated runtime.

**FlashAttention** (Dao et al., 2022) fuses the whole thing:
QKᵀ-chunk → running softmax → ×V-chunk, tile by tile, never writing
the N×N matrix at all. The enabler is **online softmax** — an algebraic
reformulation that processes scores block-by-block while maintaining a
running max and running sum, rescaling the partial output as it goes.
The N×N intermediate exists only as small tiles in shared memory.
Result: 2–4× faster and O(N) instead of O(N²) memory — long-context
LLMs are practical because of this kernel.

Its lesson generalizes: **the biggest kernel wins come from
restructuring the math to fit the memory hierarchy, not from polishing
the existing sequence of ops.** Compilers can't (yet) find
FlashAttention; a person did. This is the strongest argument that
kernel engineering remains a human skill at the frontier.

# Reducing launch overhead when you can't fuse

- **CUDA Graphs**: record a whole sequence of launches once, replay it
  with one CPU call per step — standard in LLM decode loops (Metal has
  no direct equivalent; its command-buffer model amortizes differently).
- **Megakernels / persistent kernels**: one kernel that stays resident
  and executes the entire model layer-by-layer internally — the extreme
  endpoint, used by some inference engines for small models.
- **Compiler fusion**: `torch.compile`, XLA, TensorRT automatically
  fuse elementwise chains and epilogues. Reliable for easy fusions,
  not for FlashAttention-class restructurings.
