---
type: Concept
title: Subproblem 3 — Occupancy and latency hiding
description: Keeping arithmetic units busy while memory requests are in flight; the register/shared-memory/occupancy balancing act.
tags: [subproblems, occupancy]
timestamp: 2026-07-19T00:00:00Z
---

# The problem

Every memory access stalls for hundreds of cycles
([memory hierarchy](/foundations/memory-hierarchy.md)). A CPU hides
such stalls with caches and out-of-order execution. A GPU hides them
with *other threads*: when warp 7 stalls on a load, the SM's scheduler
issues instructions from warp 12 instead, zero-cost, because every
warp's registers stay resident on-chip. Stalls disappear — *provided
enough warps are resident to switch between*. Arranging that is this
subproblem.

# Occupancy

**Occupancy** = resident warps per SM ÷ the hardware maximum (64 on
most NVIDIA parts). What limits it: an SM has fixed pools of registers
(e.g. 65,536) and shared memory, split among resident blocks. The more
each thread/block consumes, the fewer fit:

- 32 registers/thread → 2048 threads resident (100%).
- 128 registers/thread → 512 threads (25%).
- 100 KB shared memory per block on a 228 KB SM → 2 blocks resident,
  whatever the register count.

So the [tiling](/subproblems/decomposition-and-tiling.md) choices that
maximize data reuse (big tiles → many registers, much shared memory)
*directly reduce* the warp count available for latency hiding. This
tension is the central resource-allocation problem of kernel tuning.

# More occupancy is not always better

The goal is hidden latency, not high occupancy per se. Two regimes:

- **Memory-bound kernels** want many warps in flight — each warp's
  loads are independent, and more outstanding requests = more of the
  bandwidth actually used.
- **Compute-bound kernels** (e.g. a well-tiled GEMM) often run *better*
  at 25–50% occupancy: fewer threads, each holding a fat register tile,
  with stalls hidden by **instruction-level parallelism** (ILP —
  independent instructions within one thread that the scheduler can
  issue back-to-back) rather than by thread count. The classic
  reference is Volkov's "Better Performance at Lower Occupancy."

A practical failure mode: the compiler runs out of registers and
**spills** thread-private data to slow memory — usually a cliff. Kernel
authors watch "registers per thread" in compiler output the way chefs
watch oven temperature.

# Latency hiding beyond thread count

- **Software pipelining / async copies** — overlap next-tile fetch with
  current-tile compute ([memory access](/subproblems/memory-access.md)).
- **Unrolling** — `#pragma unroll` exposes independent iterations as
  ILP.
- **Warp specialization** — dedicate producer warps to memory,
  consumer warps to math (Hopper-era GEMM/attention kernels).

# Apple-flavored note

The same economics apply on Apple GPUs (threadgroup occupancy vs.
register pressure), but with a twist: M3-generation GPUs introduced
**dynamic caching**, hardware that allocates register/cache/threadgroup
storage on demand rather than statically, claiming better average
occupancy with less manual tuning. Public detail is thin — exactly the
kind of behavior to characterize empirically in
[the next phase](/next-steps.md).
