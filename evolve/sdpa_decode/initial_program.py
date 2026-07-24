"""sdpa decode — evolution target (campaign #2).

Contract (signature and semantics are FIXED):
  sdpa_decode(q, k, v, scale) -> (1, H, 1, hd) float16
    q: (1, H, 1, hd) fp16 — one decode step's query
    k, v: (1, KVH, L, hd) fp16 — the KV cache (GQA: H % KVH == 0,
      each KV head serves H/KVH query heads)
    scale: python float (typically hd**-0.5)
    out == softmax(q @ k^T * scale) @ v, computed at fp32 accuracy.

L is ARBITRARY (KV caches grow one token per step) — hidden shapes
include non-round lengths. Must be bit-deterministic across calls:
no float atomics; deterministic reduction order only. No caching
between calls. Any MLX ops allowed, including custom Metal kernels
via mx.fast.metal_kernel.
"""

import mlx.core as mx


# EVOLVE-BLOCK-START
def sdpa_decode(q, k, v, scale):
    """Current implementation: MLX's library kernel (the incumbent —
    measured 49-71% of memory-bandwidth roofline at product shapes).
    Replace with anything faster that stays correct."""
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
# EVOLVE-BLOCK-END
