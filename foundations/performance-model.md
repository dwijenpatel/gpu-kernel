---
type: Concept
title: Reasoning about kernel performance — arithmetic intensity and the roofline model
description: The back-of-envelope framework that predicts whether a kernel is compute-bound or memory-bound, and what its speed limit is.
tags: [foundations, performance]
timestamp: 2026-07-19T00:00:00Z
---

# Two speed limits

Every kernel is constrained by two hardware ceilings:

1. **Peak compute** — how many arithmetic operations per second the chip
   can execute. Measured in **FLOPS** (floating-point operations per
   second). H100: ~989 TFLOPS at BF16 precision on tensor cores.
2. **Peak memory bandwidth** — how many bytes per second device memory
   can deliver. H100: ~3.35 TB/s.

Which ceiling applies to *your* kernel depends on one number:

**Arithmetic intensity** = FLOPs performed ÷ bytes moved to/from device
memory. Units: FLOP/byte.

The hardware's balance point (**ridge point**) is peak-compute ÷
peak-bandwidth. For an H100 at BF16: 989e12 / 3.35e12 ≈ **295
FLOP/byte**. Below that intensity your kernel is **memory-bound** (the
arithmetic units idle, waiting on memory); above it, **compute-bound**
(memory keeps up; the arithmetic units are the limit).

The **roofline model** is just this plotted: attainable FLOPS vs.
arithmetic intensity is a rising line (bandwidth × intensity) capped by
a flat roof (peak compute). Your kernel sits somewhere under the roof;
the model tells you the best it could possibly do.

# Worked examples

**Vector add** (`c[i] = a[i] + b[i]`, float32): per element, 1 FLOP; 12
bytes moved (read a, read b, write c). Intensity = 1/12 ≈ **0.08
FLOP/byte** — thousands of times below the ridge. Hopelessly
memory-bound: the H100's speed limit here is 3.35 TB/s ÷ 12 B = ~280
billion elements/s, i.e. 0.03% of peak FLOPS. *No cleverness can
improve this kernel beyond reaching full bandwidth* — the only wins
available are perfect [coalescing](/foundations/memory-hierarchy.md)
and [fusing it into neighboring kernels](/subproblems/fusion-and-launch-overhead.md).

**Matrix multiply** (N×N, half precision): 2N³ FLOPs on 6N² bytes →
intensity = N/3. For N=4096: ~1365 FLOP/byte — comfortably
compute-bound *if implemented with enough data reuse*. This is why
matmul is the one operation that can saturate a GPU's arithmetic, and
why [tiling](/subproblems/decomposition-and-tiling.md) exists: the
naive version re-reads inputs N times and lands memory-bound despite
the favorable math.

**Matrix–vector multiply** (N×N matrix × N-vector, the shape of LLM
token generation): 2N² FLOPs on ~2N² bytes (must read the whole matrix
once, fp16) → intensity ≈ **1 FLOP/byte**. Memory-bound, always, no
matter the implementation. This single fact shapes the entire economics
of [LLM inference](/model-serving/inference-anatomy.md).

# How this guides a kernel author

The first question about any kernel is never "how do I optimize it" but
"what is it bound by":

- **Memory-bound** → count bytes. Reach full bandwidth (coalescing,
  enough parallelism in flight), then *reduce bytes*: lower precision
  ([quantization](/subproblems/specialized-units.md)), fusion, better
  reuse. FLOPs are free; wasting arithmetic to save bytes is a good
  trade.
- **Compute-bound** → count FLOPs. Reach peak arithmetic (tensor
  cores, [latency hiding](/subproblems/occupancy-and-latency-hiding.md)),
  and don't spend transistors' time on anything but the math.

Practitioners speak of achieving "X% of roofline" — the fraction of the
model-predicted limit a kernel actually attains. A mature kernel on a
mature platform reaches 70–95%. Measuring this gap on Apple Silicon,
where tooling and libraries are younger, is a core task for
[the next phase](/next-steps.md).

# Two utilization metrics you will meet in serving

- **MFU** (model FLOPs utilization): achieved FLOPS ÷ peak FLOPS,
  counting only the model's mathematically required FLOPs. The
  compute-bound scorecard.
- **MBU** (model bandwidth utilization): achieved bytes/s ÷ peak
  bandwidth. The memory-bound scorecard, standard for
  [LLM decode](/model-serving/serving-metrics.md).
