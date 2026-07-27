"""Campaign #4 seed: the shipping sequential gated-delta kernel, wrapped.

Scores 1.00 by construction — it IS the incumbent. The campaign's job is
to replace the T-sequential recurrence (1024 dependent steps per thread,
two simd_sums each, measured at ~0.5 TFLOPS / ~4 GB/s = 3% of either
ceiling) with the chunked/WY formulation whose math is in the prompt
pack. 4.05s of a 35.5s TTFT rides on it.

Contract:
  gdn_chunk(q, k, v, g, beta, state) -> (y, state_out)
    q, k : (1, T, Hk, Dk) bf16      v: (1, T, Hv, Dv) bf16
    g    : (1, T, Hv) fp32          beta: (1, T, Hv) bf16
    state: (1, Hv, Dv, Dk) fp32 or None
    y    : (1, T, Hv, Dv) bf16      state_out: (1, Hv, Dv, Dk) fp32
  Semantics per step t (matching mlx_lm.models.gated_delta exactly):
    S <- g_t * S
    delta = beta_t * (v_t - S k_t)
    S <- S + outer(delta, k_t)
    y_t = S q_t
  GQA: Hv % Hk == 0; kv head h uses k/q head h // (Hv//Hk).
"""

from mlx_lm.models.gated_delta import gated_delta_kernel

import mlx.core as mx


# EVOLVE-BLOCK-START
def gdn_chunk(q, k, v, g, beta, state):
    """Incumbent: mlx-lm's sequential recurrence kernel."""
    if state is None:
        B, _, _, _ = q.shape
        Hv, Dv = v.shape[2], v.shape[3]
        Dk = k.shape[3]
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)
    return gated_delta_kernel(q, k, v, g, beta, state, None)
# EVOLVE-BLOCK-END
