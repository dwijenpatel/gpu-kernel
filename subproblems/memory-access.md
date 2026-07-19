---
type: Concept
title: Subproblem 2 — Memory access optimization
description: Coalescing, bank conflicts, vectorized and asynchronous loads — arranging data movement so the memory system runs at full speed.
tags: [subproblems, memory]
timestamp: 2026-07-19T00:00:00Z
---

# The problem

The [memory hierarchy](/foundations/memory-hierarchy.md) delivers its
rated bandwidth only for the access patterns it was built for. This
subproblem is making your kernel's actual loads and stores match those
patterns. It has a handful of recurring techniques.

# Coalescing (device memory)

Covered in [memory hierarchy](/foundations/memory-hierarchy.md):
threads of a warp should touch consecutive addresses. The classic
worked example is **matrix transpose** — copying A into Aᵀ. Reading A
row-wise is coalesced, but writing Aᵀ then means column-wise
(strided) writes, or vice versa; one side is always bad. The fix:

1. Block reads a 32×32 tile of A row-wise (coalesced) into shared
   memory.
2. Barrier.
3. Block writes the tile out *transposed*, reading shared memory
   column-wise (cheap — it's on-chip) and writing device memory
   row-wise (coalesced).

Shared memory acts as a pattern-conversion buffer. This trick — stage
through shared memory to convert an unfavorable global pattern into a
favorable one — is ubiquitous.

# Bank conflicts (shared memory)

Shared memory is striped across 32 **banks**; addresses 0,1,2,…31 (in
4-byte words) land in banks 0,1,2,…31, then wrap. If two threads of a
warp access *different words in the same bank*, the accesses serialize.

The transpose above hits this exactly: a 32×32 float tile puts every
element of a column in the same bank, so the column-wise shared-memory
read serializes 32-way. Standard fix is comically simple — pad the
array:

```cuda
__shared__ float tile[32][33];   // 33, not 32: skews columns across banks
```

The unused 33rd column shifts each row by one bank, spreading columns
across all banks. Swizzled (bit-permuted) index schemes achieve the
same without wasting space; NVIDIA's Hopper hardware bakes swizzle
modes into its memory-copy engine.

# Vectorized access

Loading 16 bytes per thread per instruction (`float4` in CUDA) instead
of 4 quarters the instruction count for the same traffic and helps the
hardware issue maximal-width transactions. Cheap win when alignment
allows.

# Overlapping copy and compute (async pipelines)

Even perfectly coalesced loads take ~400+ cycles to arrive. Modern
kernels hide this by **software pipelining**: while computing on tile
*k*, asynchronously fetch tile *k+1*.

- Ampere added `cp.async` (copy device→shared without occupying the
  threads); Hopper added the **TMA** (Tensor Memory Accelerator — a
  dedicated engine that moves whole multi-dimensional tiles given a
  descriptor).
- The kernel becomes a pipeline: `prefetch(k+1); compute(k); barrier;`
  with 2–4 tile buffers in shared memory (**multi-buffering**).
- Hopper's flagship kernels go further with **warp specialization**:
  some warps do nothing but feed the pipeline (producers) while others
  only compute (consumers) — an assembly line inside one block.

On Apple GPUs the same staging pattern exists (threadgroup memory), but
the async-copy/TMA machinery largely does not — one of the concrete
capability gaps to quantify in [the Apple deep dive](/next-steps.md).

# Layout choices above the kernel

Sometimes the right fix is upstream: store the data differently.
Row-major vs. column-major, **AoS vs. SoA** (array-of-structures vs.
structure-of-arrays — SoA puts each field contiguous, which coalesces),
padded/swizzled tensor layouts chosen by the framework. Kernel authors
negotiate with the layer above about layout more often than outsiders
expect.
