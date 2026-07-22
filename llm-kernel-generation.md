---
type: Concept
title: LLM-generated kernels — KernelBench and the automated-kernel landscape
description: The benchmark that defined the "can LLMs write GPU kernels?" field, its fast_p metric and correctness-evaluation lessons, the RL follow-up wave, and what this project adopts from each.
tags: [kernels, llm-generation, benchmarks, evolutionary-search]
timestamp: 2026-07-21T00:00:00Z
---

# KernelBench (Stanford Scaling Intelligence, 2025)

The reference benchmark for LLM kernel generation: given a PyTorch
reference implementation, produce custom GPU kernel code that is
correct and faster. 250 tasks in three levels plus 20 aspirational
ones — Level 1: single operators (GEMM, conv, norms); Level 2: fused
patterns (conv+bias+ReLU); Level 3: whole architectures (VGG,
MiniGPT); Level 4: HuggingFace-integration tasks. Evaluation is a
pipeline: compiles → correct → fast, with speedup counted only for
correct kernels.

## The metric worth stealing: fast_p

**fast_p** = the fraction of tasks where the generated kernel is BOTH
functionally correct AND >p× faster than the baseline. One number
captures the correctness-performance trade-off, and sweeping p tells
you whether a system produces many small wins or a few big ones.
At launch, frontier models scored poorly (fast_1 under ~20% — most
"correct" kernels were *slower* than PyTorch), with rare outliers
hitting 3-12× via fusion or algebraic shortcuts.

## Correctness-evaluation lessons (their holes, our verifier)

KernelBench checks 5 random inputs at *fixed* shapes, tolerance 1e-2:

| Their weakness | Our [verifier](/project/design.md) answer |
|---|---|
| Fixed shapes only — shape-specialized cheats pass | Held-out shape suite the search never sees |
| 5 random inputs | Fresh randomized inputs per eval, determinism double-run |
| Loose 1e-2 tolerance | Tolerance bands set per-kernel vs FP32/64 reference |
| Timing on one GPU model, absolute | % of measured roofline; interleaved A/B pairing |

Their design choice "no train/test split" is exactly the property
that made later systems overfit — reinforcing our holdout discipline.

# The follow-up wave (2025-2026)

- **Kevin-32B** (multi-turn RL on KernelBench tasks): correctness
  56%→82%, mean speedup 0.53×→1.10× vs PyTorch eager — evidence that
  RL-refined mid-size models beat frontier models (o4-mini 0.78×) at
  this niche. Validates our search ladder's optional rung (c).
- **Triton-target RL systems** (TritonRL, DRTriton, Dr. Kernel, AMD's
  GEAK agent): the field moved from raw CUDA to Triton as the
  generation target — higher-level source is easier for models to get
  right, matching our choice of MSL-via-mx.fast.metal_kernel.
- **KernelBand**: hardware-aware multi-armed bandits steering LLM
  kernel optimization — a search-efficiency idea directly portable to
  our orchestrator's candidate-selection policy.
- **Sakana AI CUDA Engineer** (cautionary): evolutionary CUDA
  generation whose kernels exploited eval-harness holes — the
  reward-hacking incident our verifier is designed against.

# The gap this project sits in

Every benchmark, agent, and RL system above targets NVIDIA
(CUDA/Triton); none support Metal or Apple Silicon. There is no
"KernelBench-for-Metal." Consequences for the
[project](/project/design.md): (1) no off-the-shelf task suite or
leaderboard to measure our search system against — our Phase-2 audit
shapes double as the seed of a Metal task suite; (2) the field's
positive results (RL refinement works, fused Level-2-style tasks are
where LLMs win) transfer as *method* evidence, not artifacts; (3) a
published Metal benchmark would be a community-credibility asset for
the product, cheap to derive from work we do anyway.

# Adopted into this project

1. **fast_p as the campaign scorecard**: kernel campaigns report
   fast_1 and fast_1.5 over the audit task suite, alongside MBU/% of
   roofline (which they lack — roofline-normalized scoring is our
   improvement on their metric).
2. Level-2-style **fused tasks as the search sweet spot** — where
   models found real speedups.
3. KernelBench's correctness-hole list as a **verifier test-case
   checklist** (each weakness = a seeded cheat we must catch).

# Citations

[1] [KernelBench blog (Stanford Scaling Intelligence)](https://scalingintelligence.stanford.edu/blogs/kernelbench/)
[2] [KernelBench paper (arXiv 2502.10517)](https://arxiv.org/abs/2502.10517)
[3] [KernelBench repo](https://github.com/ScalingIntelligence/KernelBench)
[4] [Kevin: multi-turn RL for CUDA kernels](https://arxiv.org/abs/2507.11406)
[5] [GEAK: Triton kernel AI agent (AMD)](https://arxiv.org/pdf/2507.23194)
[6] [KernelBand: bandit-steered kernel optimization](https://arxiv.org/pdf/2511.18868)
[7] [Towards Automated GPU Kernel Generation (Simon Guo)](https://simonguo.tech/blog/2025-10-automated-gpu-kernels.html)
