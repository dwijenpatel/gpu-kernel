---
type: Concept
title: GPUs vs. CPUs — throughput machines vs. latency machines
description: Why GPUs exist, how their design philosophy differs from CPUs, and the vocabulary for talking about them.
tags: [foundations, hardware]
timestamp: 2026-07-19T00:00:00Z
---

# The core idea

A **CPU** (central processing unit) is designed to make *one stream of
instructions finish as fast as possible*. It spends most of its silicon
on machinery that accelerates a single thread: large caches, branch
predictors (hardware that guesses which way an `if` will go), and
out-of-order execution (running instructions early when their inputs are
ready). A modern laptop CPU has ~8–16 **cores** (independent processors
on one chip), each very smart.

A **GPU** (graphics processing unit) makes the opposite bet: it is
designed to make *an enormous number of identical, independent
computations finish quickly in aggregate*. It strips out most of the
single-thread machinery and spends the silicon on thousands of simple
arithmetic units instead. Any one computation on a GPU is *slower* than
on a CPU; the win is doing tens of thousands of them at once.

The standard terms for this tradeoff:

- **Latency** — how long one operation takes, start to finish.
- **Throughput** — how many operations complete per second, in total.

CPUs are latency-optimized; GPUs are throughput-optimized.

# Example: adding two arrays

Suppose you must compute `c[i] = a[i] + b[i]` for 10 million elements.

- A CPU runs a loop. Even with **SIMD** (single instruction, multiple
  data — CPU instructions that process e.g. 8 numbers at once) and all
  cores busy, it processes maybe a few hundred numbers per clock cycle.
- A GPU assigns each element (or a small chunk) to its own **thread** (an
  independent sequence of execution) and runs tens of thousands of them
  simultaneously. The whole array is processed in a few sweeps.

This only works because the 10 million additions are *independent* —
element 5 doesn't need element 4's result. Problems with that shape are
called **data-parallel**, and they are the reason GPUs exist. Graphics
was the original data-parallel workload (millions of pixels, same
shading math per pixel); machine learning is the one that matters today
(matrix multiplications are billions of independent multiply-adds).

# Why GPUs won machine learning

Neural networks spend almost all of their time in **matrix
multiplication** (multiplying grids of numbers together — see
[performance model](/foundations/performance-model.md) for why this
specific operation is GPU-friendly). Matrix multiplication is perfectly
data-parallel and reuses each input value many times, which lets a GPU
keep its thousands of arithmetic units fed. A single NVIDIA H100 GPU
performs on the order of 10^15 floating-point operations per second
(a **petaFLOP**) on ML-typical number formats — roughly 100–1000× a
CPU's throughput on the same task.

# What a GPU cannot do well

- **Branchy, serial logic** — parsing, tree walking, business logic. One
  smart CPU core beats the GPU.
- **Small problems** — launching work on a GPU has fixed overhead
  (microseconds); adding 100 numbers is faster on the CPU.
- **Irregular data movement** — chasing pointers through a linked list
  defeats the memory system (see
  [memory hierarchy](/foundations/memory-hierarchy.md)).

Real systems therefore split work: the CPU (called the **host** in GPU
programming) orchestrates, and the GPU (the **device**) executes the
data-parallel heavy lifting. The program the host sends to the device is
the **kernel** — the subject of [the next concept](/foundations/kernels.md).
