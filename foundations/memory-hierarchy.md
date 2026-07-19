---
type: Concept
title: The GPU memory hierarchy
description: Registers, shared memory, caches, and device memory — capacities, speeds, and why memory dominates kernel design.
tags: [foundations, memory]
timestamp: 2026-07-19T00:00:00Z
---

# The single most important fact in kernel programming

Moving data costs far more than computing on it. On a modern GPU,
reading a number from main memory costs roughly 100× more time and
energy than multiplying it by another number. Nearly every technique in
this bundle is ultimately about *not touching main memory*.

# The hierarchy

From fastest/smallest to slowest/largest (NVIDIA terms; Apple/AMD
equivalents in parentheses):

| Level | Scope | Typical size | Approx. latency | Notes |
|---|---|---|---|---|
| **Registers** | per thread | ~255 × 32-bit per thread | ~1 cycle | Private variables live here. |
| **Shared memory** (threadgroup memory) | per block | 48–228 KB per SM | ~20–30 cycles | Programmer-managed scratchpad; the key tool for data reuse. |
| **L2 cache** | whole GPU | 40–96 MB | ~200 cycles | Hardware-managed. |
| **Device memory** — HBM on datacenter GPUs (unified memory on Apple) | whole GPU | 24–192 GB | ~400–800 cycles | "Global memory". All kernel inputs/outputs start and end here. |

**HBM** (high-bandwidth memory) is DRAM stacked next to the GPU die;
an H100 reads it at ~3.35 **TB/s** (terabytes per second). That sounds
huge, but the same chip computes ~990 trillion floating-point operations
per second — so per byte fetched, the GPU can do ~300 operations. Any
kernel doing less arithmetic per byte than that is limited by memory,
not compute (formalized in the
[performance model](/foundations/performance-model.md)).

A useful mental model: registers and shared memory are your workbench;
device memory is a warehouse across the street. Plan trips accordingly.

# Coalescing: how to read the warehouse at full speed

Device memory delivers full bandwidth only for wide, contiguous
transfers. The hardware services memory requests per **warp** (32
threads — see [execution model](/foundations/execution-model.md)): if
the 32 threads read 32 *consecutive* 4-byte values, the hardware
**coalesces** them into a few full-width transactions. If each thread
reads from a scattered address, each becomes its own transaction and
effective bandwidth collapses — often by 10–30×.

```cuda
// Coalesced: adjacent threads → adjacent addresses. Full bandwidth.
float x = data[threadIdx.x];

// Strided: adjacent threads 128 floats apart. Terrible.
float x = data[threadIdx.x * 128];
```

The strided pattern arises constantly in real code — e.g. reading a
matrix column-wise when it is stored row-wise. The standard fix is to
stage data through shared memory (see
[memory access](/subproblems/memory-access.md)).

# Shared memory: the reuse engine

Shared memory exists so a block can load data from device memory *once*
and use it *many times*. Example — tiled matrix multiply: each block
loads a 128×128 tile of A and of B into shared memory (one trip to the
warehouse), then every thread in the block reads those tiles dozens of
times at workbench speed. This turns a memory-bound naive kernel into a
compute-bound fast one; the arithmetic is unchanged, only the traffic
differs. Worked through in
[decomposition & tiling](/subproblems/decomposition-and-tiling.md).

Caveat: shared memory is divided into **banks** (independent stripes,
usually 32); if multiple threads in a warp hit different addresses in
the same bank, accesses serialize (**bank conflict**) — see
[memory access](/subproblems/memory-access.md).

# Discrete vs. unified memory

On a **discrete GPU** (a separate card, e.g. any NVIDIA datacenter GPU),
device memory is physically separate from the CPU's RAM. Data must be
copied over **PCIe** (the expansion bus, ~64 GB/s — 50× slower than
HBM) or NVLink. Managing these transfers is part of the programming
model.

On **Apple Silicon**, the CPU and GPU share one physical pool of RAM —
**unified memory**. There are no copies; the GPU reads at the same
~100–800 GB/s (model-dependent) the CPU sees, and total capacity can be
huge (up to 192 GB on M2 Ultra) though bandwidth is well below HBM.
This reshapes both the programming model and which workloads make sense
— explored in [Apple Silicon](/platforms/apple-silicon.md) and the
[NVIDIA vs. Apple comparison](/platforms/nvidia-vs-apple.md).
