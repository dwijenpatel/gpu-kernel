---
type: Concept
title: Where kernels matter — the handful of kernels that run the AI economy
description: The concentration of serving time in a few kernel families, and case studies — GEMM, FlashAttention, PagedAttention, quantized GEMM.
tags: [model-serving, kernels, case-studies]
timestamp: 2026-07-19T00:00:00Z
---

# Concentration

Profile an LLM serving workload and a striking fact appears: ~95% of
GPU time falls in a handful of kernel families. This concentration is
why individual kernels have names, papers, and reputations — a few
thousand lines of kernel code sit on the critical path of the entire
AI industry's cost structure.

| Kernel family | Share of time (typical) | Bound by |
|---|---|---|
| GEMM (weight matmuls) | 50–70% | Compute (prefill/large batch); bandwidth (decode) |
| Attention | 15–40% (grows with context length) | Bandwidth (decode), compute (prefill) |
| Norms, activations, embeddings, sampling | ~5–10% | Bandwidth; launch overhead |
| Cross-GPU communication (multi-GPU) | 5–20% | Interconnect |

# Case studies

**GEMM** — the most optimized routine in computing. NVIDIA ships it as
cuBLAS (closed) and CUTLASS (open templates); hitting >90% of peak
requires every technique in [subproblems](/subproblems/index.md)
simultaneously. The open question per platform is how close its GEMM
gets to peak — on NVIDIA the answer is ~95%+; on Apple, part of
[the next investigation](/next-steps.md).

**FlashAttention** — the case study in algorithmic fusion; detailed in
[fusion](/subproblems/fusion-and-launch-overhead.md). Made long context
economically viable. Successors (FlashAttention-2/3, FlashDecoding)
were each driven by hardware shifts (Hopper's TMA/warp specialization)
or workload shifts (decode's single-query shape) — kernel work is never
"done"; it tracks hardware and workload evolution.

**PagedAttention** (vLLM, 2023) — the [KV
cache](/model-serving/inference-anatomy.md) was traditionally allocated
contiguously per request at max length, wasting 60–80% of GPU memory to
fragmentation and over-reservation. PagedAttention borrows virtual
memory's idea: carve the cache into fixed-size **blocks** (pages),
translate through a block table inside the attention kernel. Waste
drops to <4%, batch sizes and throughput jump 2–4×. Notable lesson: a
*systems* idea (paging), but it only works because someone wrote the
attention kernel that reads scattered pages at full speed. Systems
innovations in serving are gated on kernel support.

**Quantized GEMM (Marlin, GPTQ/AWQ kernels)** — INT4 weights × FP16
activations with on-the-fly dequantization
([specialized units](/subproblems/specialized-units.md)), reaching
near-4× decode speedup vs. FP16. The difficulty is keeping tensor cores
fed while dequantizing in the load shadow; naive implementations get
1.5× where Marlin-class kernels get 3.7×. Kernel quality, not the
quantization idea, determines realized value.

**The long tail** — sampling, norms, rotary embeddings: individually
tiny, collectively significant via
[launch overhead](/subproblems/fusion-and-launch-overhead.md) during
decode; the fix is fusion and CUDA-graph-style replay.

# The takeaway for this bundle's purpose

A platform's ML serving competitiveness ≈ the quality of its top ~10
kernels. NVIDIA's are within a few percent of theoretical limits after
15 years of investment. The corresponding question for Apple Silicon —
which of these kernel families exist there, at what fraction of
roofline, and where the gaps are — is precisely
[the next phase](/next-steps.md).
