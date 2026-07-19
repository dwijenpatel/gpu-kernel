---
type: Concept
title: The GPU execution model — threads, warps, blocks, grids
description: The thread hierarchy every GPU platform shares, SIMT execution, and why divergence and the shape of the hierarchy matter.
tags: [foundations, execution-model]
timestamp: 2026-07-19T00:00:00Z
---

# The thread hierarchy

Every mainstream GPU platform organizes the threads of a kernel launch
into the same three-level hierarchy. The names differ by vendor; the
structure does not.

| Level | NVIDIA (CUDA) | Apple (Metal) | AMD (HIP) | What it is |
|---|---|---|---|---|
| 1 | thread | thread | work-item | One logical instance of the kernel function. |
| 2 | **warp** (32 threads) | **simdgroup** (32) | **wavefront** (64 or 32) | Threads the hardware physically executes in lockstep. |
| 3 | **block** / threadblock | **threadgroup** | workgroup | Threads that can share fast on-chip memory and synchronize. |
| — | **grid** | grid | grid | All blocks of one launch. |

And the hardware they map onto:

- An NVIDIA GPU is an array of **SMs** (streaming multiprocessors) —
  e.g. 132 on an H100. Apple's equivalent is the **GPU core** (e.g. 40
  on an M3 Max). Each block/threadgroup is assigned to exactly one
  SM/core and stays there until it finishes; the grid's blocks are
  distributed across all SMs.

# SIMT: how threads actually execute

The hardware does not run each thread independently. It runs a warp's
32 threads in **lockstep**: one instruction is fetched and all 32
threads execute it on their own data. This style is called **SIMT**
(single instruction, multiple threads).

The programmer-visible consequence is **divergence**. If threads within
one warp take different branches:

```cuda
if (data[i] > 0)   // some threads in the warp: true, others: false
    x = expensive_a();
else
    x = expensive_b();
```

the warp executes *both* paths, with the non-participating threads
masked off. Both costs are paid. Divergence across *different* warps is
free — only intra-warp divergence hurts. Fast kernels are written so
that neighboring threads (which share a warp) take the same paths.

# Why the hierarchy is shaped this way

Each level exists because of a hardware capability:

- **Warp/simdgroup (level 2)** — matches the width of the physical
  execution units. Threads in a warp can also exchange values directly
  through registers (**warp shuffles** / simdgroup functions), the
  cheapest communication on the machine.
- **Block/threadgroup (level 3)** — the largest set of threads that can
  cooperate. Only threads in the same block share **shared memory**
  (fast on-chip scratchpad — see
  [memory hierarchy](/foundations/memory-hierarchy.md)) and can wait for
  each other at a **barrier** (`__syncthreads()` in CUDA — a point all
  threads must reach before any proceeds).
- **Grid** — blocks are *forbidden* from depending on each other within
  a launch (no cross-block barrier, in the basic model). This
  restriction is what lets the hardware schedule blocks in any order
  onto however many SMs the chip has — the same kernel scales from a
  laptop GPU with 10 SMs to a datacenter GPU with 132.

# Example: mapping a matrix multiplication

To compute C = A × B for 4096×4096 matrices, a typical mapping is:

- Each **block** (say 256 threads) owns one 128×128 **tile** (rectangular
  sub-region) of the output C.
- Grid = (4096/128)² = 1024 blocks — plenty to fill every SM.
- Within the block, each **warp** owns a 64×32 sub-tile; each **thread**
  computes a small fistful of output values.

This nesting — grid tile → block tile → warp tile → thread values — is
the universal skeleton of high-performance kernels, covered in
[decomposition & tiling](/subproblems/decomposition-and-tiling.md).

# Choosing launch dimensions

The programmer picks block size (threads per block) and grid size at
launch time. Rules of thumb: block size a multiple of the warp size
(else the last warp runs partially empty); enough blocks to cover every
SM several times over (so no SM idles); and block size constrained by
per-thread register and shared-memory appetite — the subject of
[occupancy](/subproblems/occupancy-and-latency-hiding.md).
