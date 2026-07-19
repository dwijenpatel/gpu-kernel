---
type: Concept
title: What a kernel is, and what kernel programming is
description: The definition of a GPU kernel, a first working example in CUDA and Metal, and what "GPU kernel programming" means as a discipline.
tags: [foundations, kernels]
timestamp: 2026-07-19T00:00:00Z
---

# Definition

A **kernel** is a function that runs on the GPU, written once but
executed simultaneously by many threads, where each thread uses its own
ID to decide which piece of data to work on.

(The name is unrelated to an operating-system kernel; it comes from the
older mathematical sense of "the core routine applied at every point.")

This is the fundamental mental shift from CPU programming: you do not
write a loop over the data. You write *the body of the loop*, and the
hardware runs every iteration at once.

# First example: vector addition

CPU version — a loop:

```c
for (int i = 0; i < n; i++)
    c[i] = a[i] + b[i];
```

GPU version in **CUDA** (NVIDIA's GPU programming language, a C++
dialect — see [NVIDIA platform](/platforms/nvidia-cuda.md)):

```cuda
__global__ void add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // this thread's ID
    if (i < n)
        c[i] = a[i] + b[i];                          // one element only
}

// Host code launches n/256 blocks of 256 threads each:
add<<<(n + 255) / 256, 256>>>(a, b, c, n);
```

The same kernel in **Metal Shading Language** (Apple's equivalent — see
[Apple platform](/platforms/apple-silicon.md)):

```metal
#include <metal_stdlib>
using namespace metal;

kernel void add(device const float* a [[buffer(0)]],
                device const float* b [[buffer(1)]],
                device float*       c [[buffer(2)]],
                uint i [[thread_position_in_grid]]) {
    c[i] = a[i] + b[i];
}
```

Things to notice:

- `__global__` / `kernel` marks the function as GPU-executable.
- No loop. Each thread computes exactly one `c[i]`.
- The thread discovers *which* element it owns from built-in ID
  variables (`threadIdx`, `thread_position_in_grid`). The IDs and the
  grouping of threads are defined by the
  [execution model](/foundations/execution-model.md).
- The **launch** (`<<<...>>>` in CUDA) is issued from the **host** (CPU)
  and specifies how many threads to create.

# What "GPU kernel programming" means as a discipline

Writing a *correct* kernel, as above, is easy. GPU kernel programming as
a skill is about writing *fast* kernels — ones that approach the
hardware's physical limits. The gap is enormous: a naive matrix
multiplication kernel might achieve 2% of a GPU's peak speed; an expert
implementation achieves 80–95%. That 40× spread, on identical hardware,
is the discipline.

Closing the gap decomposes into recurring subproblems, each with its own
body of technique (detailed in [subproblems](/subproblems/index.md)):

1. **Decomposition & tiling** — carving the problem into chunks that map
   onto the hardware's thread hierarchy.
2. **Memory access optimization** — arranging reads/writes so the memory
   system delivers full bandwidth.
3. **Latency hiding & occupancy** — keeping arithmetic units busy while
   waiting for slow memory.
4. **Exploiting specialized units** — using matrix-multiply hardware
   (tensor cores) and low-precision formats.
5. **Synchronization & communication** — coordinating threads that must
   share results, cheaply.
6. **Fusion & launch economics** — minimizing round-trips to memory and
   kernel-launch overhead.

A kernel author works within a triangle of constraints: the algorithm's
inherent parallelism, the machine's [memory
hierarchy](/foundations/memory-hierarchy.md), and a [performance
model](/foundations/performance-model.md) that says which resource —
arithmetic or memory bandwidth — is the binding limit.

# Who writes kernels, in practice

Most ML engineers never write one: they call libraries (cuBLAS, cuDNN,
PyTorch ops) whose kernels were written by specialists at NVIDIA, Apple,
or in open source. Kernel programming becomes necessary when (a) a new
algorithm has no library implementation (FlashAttention in 2022), (b)
fusing several operations beats any sequence of library calls, or (c) a
platform's libraries are immature — the situation on
[Apple Silicon](/platforms/apple-silicon.md), and the motivation for
[the next phase of this investigation](/next-steps.md).
