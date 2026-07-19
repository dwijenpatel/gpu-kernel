# Model Serving — The Bigger Picture

How GPU kernels determine the latency, throughput, and cost of serving
ML models. The chain of reasoning: inference has two phases with
opposite hardware demands → those demands define the metrics and
tradeoffs → and a handful of named kernels sit at the bottom of all of
it.

* [Anatomy of LLM inference](inference-anatomy.md) - Prefill vs. decode, the KV cache, and batching — why one phase is compute-bound and the other memory-bound.
* [Serving metrics and tradeoffs](serving-metrics.md) - TTFT, TPOT, goodput, MFU/MBU — the measurements that define serving performance, and what pushes the latency–throughput frontier.
* [Where kernels matter](where-kernels-matter.md) - The concentration of serving time in a few kernel families; case studies of GEMM, FlashAttention, PagedAttention, and quantized GEMM.
