---
type: Report
title: NA input-format probe — Metal 4 tensor ops from MLX (harness v2)
description: Answers the census's open questions by measurement (2026-07-23) — tensor ops reachable from mx.fast.metal_kernel, int8 runs ABOVE the fp16 NA ceiling, packed int4 weights are consumed natively, fp8 does not exist, cooperative_tensor epilogues work.
tags: [project, census, m5, neural-accelerator, metal4, tensor-ops, quantization]
timestamp: 2026-07-23T13:00:00Z
---

Probe: `census/na_probe.py` (every kernel validated against an fp32
reference before timing; tile swept on the canonical combo, formats
measured at the best tile, 2048³, 30 iters, DVFS warmup). Toolchain:
Xcode 26.6, Metal Toolchain 17F109, macOS 26.5 SDK.

# The three answers the census could not give

**1. Tensor ops are reachable from `mx.fast.metal_kernel` — fully.**
`metal::tensor<..., tensor_inline>` has a raw in-shader constructor
from a device pointer + extents (found in `metal_tensor`, verified
working), so no host-side MTLTensor binding is required — plain MLX
buffers suffice, and MLX's runtime compiler accepts the Metal-4
headers as-is. `mpp::tensor_ops::matmul2d` results match `mx.matmul`
**bit-exactly**, and `cooperative_tensor` (matmul into registers →
arbitrary per-element epilogue → store) also verifies exact.
Consequence: **the evolutionary search can evolve NA kernels — with
fused epilogues — entirely inside MLX.** No library rebuild; the
metal-cpp host fallback is unnecessary.

**2. Quantized inputs are first-class NA citizens.** The supported
dtype table in `MPPTensorOpsMatMul2d.h` includes `int8` and *packed
4-bit* (`int4b_format`/`uint4b_format`, 2 nibbles/byte, low nibble =
even column along extent 0) as right-operands — and they measure at
full NA class (below). Q4 weights can feed the NA **without a dequant
pass**.

**3. fp8 does not exist.** Not in the matmul2d dtype table, and
`metal_packed_numeric` defines exactly two sub-byte formats: int4b
and uint4b. Ruled out at the API level on this toolchain; any fp8
support would be emulation we'd write ourselves.

# Measured rates (2048³, best tile 128×64, 4 simdgroups)

| combo | TFLOPS | vs fp16 library peak (15.4) |
|---|---|---|
| f16 × f16 → f16 | 12.3 | 80% (94% of `mx.matmul` at same size, 13.2) |
| bf16 × bf16 → bf16 | 12.4 | same path as f16 |
| f16 × f16 relaxed | 12.1 | no effect |
| **i8 × i8 → i32** | **18.6** | **121% — above the fp16 ceiling** |
| f16 × i4b → f16 | 10.9 | NA class |
| bf16 × i4b → bf16 | 10.9 | NA class |
| f16 × i8 → f16 | 10.4 | NA class |
| f32 × f32 → f32 | 3.5 (5.3 relaxed) | does NOT ride the NA |

Notes: i8×i8 holds 18.4–18.6 at both 2048³ and 4096³ — a stable rate,
not a cache artifact, and measured with an untuned kernel (our f16
version loses ~6% to the library at 2048 and falls to 8.3 at 4096
from naive tile scheduling — scheduling, not silicon). True int8
ceiling is **≥18.6 and plausibly >20** tuned. fp32's 9.5 TFLOPS via
`mx.matmul` (census) evidently comes from a different path than the
fp32 tensor-op route.

# What this changes

- **New prefill ceiling candidate:** `i8 × i4b → i32` is in the
  supported table. Quantized-activation prefill (LLM.int8-style)
  could target ~18.6 TFLOPS — 21% above the fp16 ceiling the audit
  scored against (current best prefill: 13.5 = 87% of 15.4).
- **Prefill without dequant:** `f16 × i4b` reads weights at 4 bits
  straight from the GGUF-style packed layout — halves weight traffic
  vs int8, removes the dequant kernel entirely.
- **Seed population upgrade:** the tensor-op formulation (30 lines)
  is already 94% of MLX's tuned kernel at 2048; cooperative-tensor
  epilogues enable fused attention (softmax in registers) and fused
  activations. These become first-class candidate genes for the
  prefill and sdpa campaigns.
- **API traps recorded** (for the search's prompt/mutation library):
  header examples are stale — real API is `is_valid_element(i)` not
  `get_mask(i)`, `#pragma unroll` not `#pragma unroll full`; packed
  formats construct from the *storage* pointer (`device uchar*`).

# Status

Harness v2 probe complete. With the audit's opportunity map, Phase 3
(MoE decode campaign) has everything it needs; the prefill campaign's
approach question — "can candidates use the NA from MLX?" — is
answered yes, with quantized inputs.
