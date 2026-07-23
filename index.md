---
okf_version: "0.1"
---

# GPU Kernel Programming — Knowledge Bundle

A ground-up map of GPU kernel programming as a technical subject: what it
is, the subproblems it decomposes into, how it drives model-serving
performance, and how the practical domains (NVIDIA datacenter GPUs vs.
Apple Silicon, etc.) differ. Written to be readable without prior GPU
background — every term is defined before it is used.

Suggested reading order: foundations → subproblems → model-serving →
platforms.

# Foundations

* [Foundations](foundations/) - What GPUs are, what a kernel is, the execution model, the memory hierarchy, and how to reason about performance.

# The Craft

* [Subproblems](subproblems/) - The recurring problems every kernel author solves: decomposition, memory access, latency hiding, specialized units, synchronization, fusion.
* [LLM-generated kernels](llm-kernel-generation.md) - KernelBench, the fast_p metric, the RL follow-up wave, and what this project adopts from the automated-kernel field.
* [OpenEvolve reviewed](openevolve-review.md) - The engine (adopted as Phase-3 orchestrator), its failed Metal-kernel example (-3.2% vs MLX; 2.8x README claim traced to a broken eval), and why the evaluator/seed/target layer is the moat.

# The Bigger Picture

* [Model Serving](model-serving/) - How kernels determine the latency, throughput, and cost of serving ML models, and which kernels matter most.

# Practical Domains

* [Platforms](platforms/) - NVIDIA/CUDA, Apple Silicon/Metal, AMD/ROCm, and the portability layers that span them; a direct NVIDIA-vs-Apple comparison.

# Active Project

* [Project](project/) - The design for the near-roofline Apple Silicon kernel project this bundle informs.

# Reference

* [Glossary](glossary.md) - One-line definitions of every term used in this bundle.
* [Next Steps](next-steps.md) - Roadmap for the follow-on investigation: the state of GPU kernel optimization on Apple Silicon.
