"""MoE decode expert-FFN block — evolution target.

The op that dominates Mixture-of-Experts decode: for one token and k
routed experts, y = sum_j probs[j] * down_j( silu(gate_j(x)) * up_j(x) ).

Contract (signatures and semantics are FIXED):

  prepare(gate, up, down) -> state          [UNTIMED, once per load]
    gate, up:   MLX-quantized stacks, logical shape (E, F, D)
    down:       MLX-quantized stack,  logical shape (E, D, F)
    each given as a (wq, s, b) tuple from mx.quantize(group_size=64,
    bits=4). Re-layout freely (split/pad/interleave — any structure of
    mx.arrays). Memory cap ~1.35x the quantized input bytes: no
    wholesale dequantization.

  moe_ffn(x, state, idx, probs) -> (1, 1, D) float16        [TIMED]
    x:     (1, 1, D) float16 — one token's activations
    idx:   (1, 1, k) uint32  — routed expert ids (fresh every call)
    probs: (1, 1, k) float16 — routing weights

Must be CORRECT for any (E, D, F, k) with D, F multiples of 64 —
hidden shapes are tested. Deterministic; no caching across calls.
Any MLX ops allowed, including custom Metal kernels via
mx.fast.metal_kernel.
"""

import mlx.core as mx

GROUP = 64
BITS = 4


# EVOLVE-BLOCK-START
def prepare(gate, up, down):
    """Current: keep MLX's stacked layout unchanged."""
    return (gate, up, down)


def moe_ffn(x, state, idx, probs):
    """Current implementation: MLX's grouped gather_qmm path (what
    mlx-lm's switch MLP does). Replace freely with anything faster
    that stays correct."""
    gate, up, down = state
    xk = mx.expand_dims(x, 2)                      # (1,1,1,D)
    g = mx.gather_qmm(xk, *gate, rhs_indices=idx, transpose=True,
                      group_size=GROUP, bits=BITS)  # (1,1,k,1,F)
    u = mx.gather_qmm(xk, *up, rhs_indices=idx, transpose=True,
                      group_size=GROUP, bits=BITS)
    h = g * mx.sigmoid(g) * u                       # silu(g)*u
    y = mx.gather_qmm(h, *down, rhs_indices=idx, transpose=True,
                      group_size=GROUP, bits=BITS)  # (1,1,k,1,D)
    w = probs.reshape(1, 1, -1, 1, 1).astype(y.dtype)
    return (y * w).sum(axis=2).squeeze(2)           # (1,1,D)
# EVOLVE-BLOCK-END
