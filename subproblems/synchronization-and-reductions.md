---
type: Concept
title: Subproblem 5 — Synchronization, communication, and reductions
description: Coordinating threads that must share results — barriers, warp shuffles, atomics — and the canonical parallel-reduction pattern.
tags: [subproblems, synchronization]
timestamp: 2026-07-19T00:00:00Z
---

# The problem

Pure data parallelism needs no coordination — vector add's threads
never speak. But most real kernels have steps where threads must
combine results: summing, finding a maximum, a softmax's normalizer.
GPU coordination primitives are cheap only at the right level of the
[thread hierarchy](/foundations/execution-model.md); using the wrong
one costs orders of magnitude.

# The toolbox, cheapest to most expensive

| Primitive | Scope | Cost | What it does |
|---|---|---|---|
| **Warp shuffle** | within a warp (32) | ~register speed | Threads read each other's registers directly (`__shfl_xor_sync`). Apple: `simd_shuffle`, plus built-in `simd_sum`/`simd_max`. |
| **Barrier** (`__syncthreads`) | within a block | tens of cycles | All threads wait; pairs with shared-memory exchange. |
| **Atomics** | any scope | tens–hundreds of cycles; serializes under contention | Indivisible read-modify-write (`atomicAdd`) to a shared location. |
| **Kernel boundary** | grid | microseconds | End the kernel; launch another. The only fully general cross-block sync. |

The grid-level entry is the important negative space: blocks of one
launch *cannot* wait for each other (they may not even be running
concurrently). If phase 2 needs all of phase 1's output, you generally
split into two kernels — which is why global synchronization pressure
and [fusion](/subproblems/fusion-and-launch-overhead.md) trade off
against each other.

# The canonical pattern: parallel reduction

Sum N numbers. Serial addition is O(N) steps; a **reduction** combines
pairwise in a tree — N/2 sums, then N/4, … — in log₂N parallel steps.
The standard kernel shape:

1. Each thread privately sums a strided slice of the input (coalesced
   loads, no coordination — the bulk of the work).
2. **Warp level**: shuffle-based tree — 5 steps collapse 32 values to 1
   without touching memory.
3. **Block level**: one partial per warp into shared memory, barrier,
   first warp reduces those.
4. **Grid level**: each block emits one partial; either a tiny second
   kernel finishes, or each block does one `atomicAdd` to a global
   accumulator.

The same skeleton computes max, mean/variance (layer-norm), and
softmax normalizers — it is inside nearly every ML kernel that isn't a
pure matmul. A note on correctness: tree order ≠ serial order, and
floating-point addition is not associative, so results differ in the
last bits run-to-run when atomics are involved — reductions are
validated by tolerance, not equality.

# Two hazards

- **Race conditions**: two threads touch the same location, at least
  one writing, unsynchronized — result nondeterministic. The GPU trap
  is subtler than on CPUs: code that happens to work warp-synchronously
  breaks when the compiler or a new architecture schedules diverged
  threads differently. Rule: every shared-memory handoff between warps
  crosses a barrier.
- **Barrier divergence / deadlock**: a barrier inside an `if` that only
  some of a block's threads reach — the others wait forever. Barriers
  must be reached by all threads of the block or none.

Modern extensions blur the strict hierarchy — CUDA cooperative groups
(grid-wide sync when all blocks are co-resident), Hopper's threadblock
clusters (adjacent blocks sharing each other's shared memory),
asynchronous barriers — but the cheap-inward/expensive-outward
gradient, and the design instinct it produces (*structure algorithms so
communication stays as local as possible*), is permanent.
