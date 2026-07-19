---
type: Concept
title: Anatomy of LLM inference — prefill, decode, and the KV cache
description: The two phases of serving a language model, why one is compute-bound and the other memory-bound, and what that implies for kernels.
tags: [model-serving, inference]
timestamp: 2026-07-19T00:00:00Z
---

# Setup: what "serving a model" computes

A transformer **LLM** (large language model) is, computationally, a
stack of layers, each dominated by matrix multiplications against the
model's **weights** (the learned parameters — e.g. 7 billion numbers,
14 GB at 16-bit, for a "7B" model) plus an **attention** step that
mixes information across the tokens of the sequence. **Tokens** are the
~4-character text chunks the model reads and emits, one at a time.

Serving a request has two phases with radically different character.

# Phase 1 — Prefill

The model ingests the entire prompt at once. All prompt tokens are
processed in parallel: the matmuls have shape [prompt_length ×
hidden_dim] × [hidden_dim × hidden_dim] — big, fat matrix-matrix
products. Per the [performance model](/foundations/performance-model.md),
intensity scales with the token dimension, so with hundreds or
thousands of prompt tokens, **prefill is compute-bound**: it saturates
tensor cores, and its speed determines **TTFT** (time to first token —
what makes the assistant feel responsive).

# Phase 2 — Decode

Generation is inherently serial: each new token depends on the previous
one. Per step, the model processes *one* token — every matmul collapses
to a **matrix–vector** product ([1 × hidden] × [hidden × hidden]). The
whole 14 GB of weights must stream from device memory to produce each
token, doing only ~2 FLOPs per weight — intensity ≈ 1 FLOP/byte,
hundreds of times below the ridge. **Decode is memory-bandwidth-bound.**

The speed limit is stark arithmetic:

> max tokens/sec ≈ memory bandwidth ÷ model bytes
>
> H100 (3.35 TB/s), 7B model @ fp16 (14 GB): ~240 tok/s ceiling.
> M3 Max (400 GB/s), same model: ~28 tok/s ceiling.

No kernel cleverness beats this line — only *moving fewer bytes*
(quantization, smaller models) or *sharing the bytes across requests*
(batching, next concept) raises it. During decode the GPU's arithmetic
units are ~99% idle. This is the single most important fact about
inference economics.

# The KV cache

Attention requires each new token to attend over all previous tokens'
**keys and values** (K and V — per-token vectors computed during
attention). Recomputing them every step would be quadratic waste, so
they are stored: the **KV cache**. It grows linearly with sequence
length and batch size, and it is *large* — for an 8B model at fp16,
roughly 0.5 MB per token: a 32k-token conversation holds ~16 GB of
cache, rivaling the weights.

Consequences:

- Decode reads weights *and* the KV cache every step — cache size
  directly costs tokens/sec.
- GPU memory capacity caps how many concurrent sequences fit —
  capping throughput.
- Managing cache memory (fragmentation, sharing common prefixes)
  became its own engineering domain — see PagedAttention in
  [where kernels matter](/model-serving/where-kernels-matter.md).
- Shrinking it (quantized KV, grouped-query attention — sharing one
  K/V set across groups of attention heads) is a live research area.

# Batching: recovering the idle arithmetic

If 32 requests decode together (**batching**), the weights are read
*once* per step and used 32 times — one matrix–vector becomes a
32-row matrix–matrix, intensity ×32, ~32× aggregate tokens/sec for
nearly free. Per-user latency degrades only mildly until intensity
approaches the ridge point.

Production servers use **continuous batching**: new requests join and
finished ones leave the batch at every step, keeping it full. The
result is the fundamental **latency–throughput tradeoff** every serving
stack tunes — quantified in [serving metrics](/model-serving/serving-metrics.md).
