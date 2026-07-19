---
type: Concept
title: Serving metrics and the latency–throughput frontier
description: TTFT, TPOT, goodput, MFU/MBU — the measurements that define serving performance, and how kernel quality moves each one.
tags: [model-serving, metrics]
timestamp: 2026-07-19T00:00:00Z
---

# The user-facing metrics

- **TTFT** (time to first token) — prompt-submit to first output token.
  Dominated by [prefill](/model-serving/inference-anatomy.md) plus
  queueing. What makes chat feel snappy.
- **TPOT** (time per output token; also ITL, inter-token latency) — the
  pace of generation afterward. Dominated by decode. Human reading
  speed ≈ 50 ms/token is a common target.
- **Request latency** = TTFT + TPOT × tokens generated.

# The operator-facing metrics

- **Throughput** — aggregate tokens/sec across all concurrent requests
  on a GPU. Divided into cost: $/million tokens.
- **Goodput** — throughput counting only requests that met their
  latency targets (SLOs). The honest metric: raw throughput can be
  inflated by batching so hard every user waits.
- **MFU / MBU** — fraction of hardware peak compute / peak bandwidth
  actually achieved ([defined here](/foundations/performance-model.md)).
  These are the *kernel quality* scorecards: they separate "our kernels
  are slow" from "our hardware is the limit."

# The frontier

[Batching](/model-serving/inference-anatomy.md) converts latency into
throughput: bigger batches → weights amortized over more requests →
higher tokens/sec/GPU and lower cost, but slower TPOT per user and
longer queues. Plotting achievable (latency, throughput) pairs gives a
**Pareto frontier** — the menu of operating points. Serving engineering
is choosing a point (interactive chat vs. overnight batch jobs sit at
opposite ends) and then *pushing the whole frontier outward*.

# What actually pushes the frontier

Ordered roughly by leverage:

1. **Better kernels** — a faster attention or GEMM kernel improves
   every point simultaneously; this is why
   [FlashAttention-class work](/subproblems/fusion-and-launch-overhead.md)
   is so valuable.
2. **Quantization** — fewer
   [bytes per weight](/subproblems/specialized-units.md) raises the
   decode ceiling directly (needs good mixed-precision kernels to
   realize).
3. **Scheduling** — continuous batching, chunked prefill (interleaving
   prefill chunks with decode steps so long prompts don't stall
   everyone's TPOT), prefix caching.
4. **Parallelism across GPUs** — tensor parallelism (splitting each
   layer's matmuls across GPUs, adding communication kernels —
   all-reduce — to every layer), pipeline parallelism, and
   disaggregated prefill (separate GPU pools for prefill and decode,
   since they stress different resources).
5. **Speculative decoding** — a small "draft" model proposes several
   tokens; the big model verifies them *in one parallel pass* (which is
   compute-shaped, hence nearly free during memory-bound decode).
   Accepted tokens arrive faster than the big model could generate
   serially.

Note that every item is either a kernel, or a scheme whose feasibility
depends on kernels existing (speculative decoding needs efficient
verification kernels; tensor parallelism needs fast fused
communication; quantization needs fused dequant-GEMMs). The stack's
ceiling is set in kernel-land — the subject of
[where kernels matter](/model-serving/where-kernels-matter.md).
