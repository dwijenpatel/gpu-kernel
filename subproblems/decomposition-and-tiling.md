---
type: Concept
title: Subproblem 1 — Decomposition and tiling
description: Carving a computation into tiles that map onto the thread hierarchy to maximize data reuse.
tags: [subproblems, tiling]
timestamp: 2026-07-19T00:00:00Z
---

# The problem

Given a computation and the three-level
[thread hierarchy](/foundations/execution-model.md), decide: what piece
of the problem does each block own? Each warp? Each thread? This choice
— the **decomposition** — determines the kernel's data-reuse pattern
and therefore, per the
[performance model](/foundations/performance-model.md), almost
everything about its speed. It is the first and most consequential
decision in any kernel.

# Tiling, worked through on matrix multiply

A **tile** is a rectangular sub-region of an array that one level of
the hierarchy processes as a unit. Matrix multiplication C = A×B is
*the* canonical example because reuse is everything there.

**Naive version** — one thread per output element:

```cuda
// Each thread: dot product of one row of A with one column of B.
float acc = 0;
for (int k = 0; k < N; k++)
    acc += A[row*N + k] * B[k*N + col];
C[row*N + col] = acc;
```

Correct, and terrible: every thread streams a full row and column from
device memory. Each element of A is fetched N times across the kernel.
Arithmetic intensity per the memory actually moved ≈ 0.25 FLOP/byte —
memory-bound at 0.1% of peak on an H100-class part.

**Tiled version** — each block owns a 128×128 tile of C:

1. Loop over the shared dimension in chunks of (say) 64.
2. Each iteration, the block cooperatively loads a 128×64 tile of A and
   a 64×128 tile of B into
   [shared memory](/foundations/memory-hierarchy.md) — one coalesced
   trip to device memory.
3. All 256 threads compute partial dot products against the staged
   tiles, each value in shared memory being read ~128 times.
4. Barrier, next chunk, repeat; finally each thread writes its
   accumulated outputs.

Each element of A is now fetched from device memory N/128 times instead
of N — a 128× traffic reduction, moving the kernel from memory-bound to
compute-bound. Nothing about the arithmetic changed.

The same logic repeats *within* the block: warps own sub-tiles staged
from shared memory into **registers**, the still-faster level. The
resulting nest — grid tile → block tile → warp tile → thread fragment —
appears in every high-performance GEMM (**GE**neral **M**atrix
**M**ultiply, the standard name for the matmul routine), and libraries
like NVIDIA's CUTLASS are literally organized as templates over these
tile sizes.

# The tradeoffs that make it hard

Tile size is a genuine optimization problem, not a formula:

- **Bigger tiles** → more reuse, less memory traffic; but more shared
  memory and registers per block → fewer blocks resident per SM → less
  [latency hiding](/subproblems/occupancy-and-latency-hiding.md).
- **Tile shape** must respect [coalescing](/subproblems/memory-access.md)
  on loads and avoid bank conflicts.
- **Edge cases**: problem sizes rarely divide evenly by tile sizes;
  boundary tiles run partially empty (**tile quantization**). Likewise
  a grid of e.g. 100 blocks on 132 SMs leaves 32 idle (**wave
  quantization**). Production libraries carry dozens of tile-size
  variants and pick per problem shape — one reason a library beats a
  single hand-written kernel across shapes.

Beyond tiling proper, decomposition includes choosing *which* dimension
to parallelize at all. Example: in [attention
kernels](/model-serving/where-kernels-matter.md), FlashAttention
parallelizes over query positions; FlashDecoding adds a split along the
key/value sequence because during token generation there is only one
query — the original decomposition left the GPU nearly empty. Same
math, different carving, order-of-magnitude difference.
