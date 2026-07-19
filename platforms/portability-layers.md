---
type: Concept
title: Portability layers — Triton, compilers, and the dream of write-once kernels
description: The tools that try to span platforms — what they deliver, what they cost, and why hand-written kernels persist.
tags: [platforms, portability, triton, compilers]
timestamp: 2026-07-19T00:00:00Z
---

# The problem they solve

A tuned kernel is wedded to one architecture's warp size, memory
banking, matrix-unit shapes, and instruction set
([subproblems](/subproblems/index.md) are universal; their *solutions*
are parochial). Rewriting per platform is expensive, so layers keep
being built to abstract it. Ordered by abstraction level:

# Triton — the current center of gravity

**Triton** (OpenAI, 2021) is a Python-embedded kernel language. You
write at **block level** — "load this tile, matmul these tiles" — and
the compiler handles the per-thread choreography: coalescing, shared
memory staging, bank-conflict avoidance, tensor-core instruction
selection, pipelining.

```python
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=mask)
                            + tl.load(y_ptr + offs, mask=mask), mask=mask)
```

It is `torch.compile`'s kernel generator and the lingua franca of
research kernels: 80–95% of hand-tuned performance for maybe 10% of
the effort, with autotuning over tile sizes built in. Backends beyond
NVIDIA (AMD official; others experimental) make it the most plausible
portability story — but note the asymmetry: *portable source, not
portable performance*; tile sizes and algorithm choices still want
per-platform retuning. **No production Apple/Metal backend exists** —
a fact that isolates the Mac from the main stream of kernel research,
and a recurring theme for [the next phase](/next-steps.md).

# Compiler stacks

`torch.compile`/Inductor, **XLA** (JAX), TVM, and the **MLIR**
infrastructure underneath modern efforts: trace the model graph, fuse
what's fusible, emit code (often Triton). Excellent at
[elementwise fusion and launch elimination](/subproblems/fusion-and-launch-overhead.md);
not yet capable of inventing FlashAttention-class algorithmic
restructurings. The pragmatic stack is compilers for the long tail +
human kernels for the hot spots.

# The standards graveyard and adjacent lands

**OpenCL** (2009) — the write-once standard that lost: Apple
deprecated it for Metal, NVIDIA slow-walked it, and its
lowest-common-denominator feature set always trailed (no portable
tensor-core story when it mattered). Its lesson shapes everything
since: *performance portability is the hard part, not source
portability.* **Vulkan compute** carries the torch (llama.cpp's Vulkan
backend is a real cross-vendor fallback); **WebGPU/WGSL** brings
compute kernels to browsers at browser-appropriate performance;
**SYCL** is the standards-track successor with Intel as patron.

# Why hand-written kernels persist

Every abstraction leaks at the frontier: new hardware features
(TMA, FP8) appear in vendor toolchains years before portable layers;
the biggest wins are [algorithmic restructurings](/subproblems/fusion-and-launch-overhead.md)
compilers can't find; and serving economics concentrate value in ~10
kernels ([where kernels matter](/model-serving/where-kernels-matter.md))
where hand-tuning pays. The stable equilibrium: **compilers own the
long tail; specialists own the top ten.**
