"""Campaign #3 seed: prefill attention at hd=256 on the Neural Accelerators.

WHY THIS SHAPE OF KERNEL. MLX has no fused prefill attention kernel at
hd=256; the call falls back to two `mx.matmul` invocations plus a
softmax. That fallback is not naive, which is the trap: those matmuls run
on the Neural Accelerators at up to 15.4 TFLOPS, so it already reaches
44% of ceiling. A fused kernel on the general-purpose ALUs was built and
measured at 0.37x against it (docs/mlx-hd256-attempt.patch). Fusing into
slower silicon loses. So this seed fuses ON the NA path, using Metal 4
tensor ops for both matmuls, and must beat 6.73 TF unmasked / 5.31 TF
causal at H16/KV2 M2048 L32768.

THE TILING IS FORCED, NOT CHOSEN. Three primitives were tested before any
kernel was written:

  matmul2d with transB      QK' from row-major K          bit-exact
  threadgroup left operand  P@V with P staged on-chip     bit-exact
  accumulation semantics    OVERWRITES its destination

The third is what sets the tile. Because the op cannot accumulate, O
needs its own buffer plus a separate landing buffer for each P@V product,
so threadgroup memory holds four arrays at once:

  Os  BQ*BD fp32   accumulator          8 KB
  PVt BQ*BD fp32   P@V landing zone     8 KB
  Ss  BQ*BK fp32   scores               2 KB
  Ps  BQ*BK half   softmaxed scores     1 KB
                                       19 KB of a 32 KB budget

BQ=8 follows from that: BQ=16 would need 36 KB and not fit. A future
candidate that finds an accumulating formulation gets BQ back, and that
is one of the more promising directions for the search.

CORRECTNESS DETAILS THAT ARE EASY TO GET WRONG. Causal masking with q
shorter than k means query i sits at absolute position L-M+i, so it
attends keys 0..L-M+i, not 0..i. Ragged key tails are masked rather than
padded, because padding K and V would copy them and copying the KV cache
is precisely the mistake that cost this project a 2x regression once
already.
"""

import mlx.core as mx

BQ, BK = 8, 64
TG = 128                       # 4 simdgroups, matching execution_simdgroups<4>

_HEADER = """
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;
using namespace mpp::tensor_ops;
"""

_SRC = """
    constexpr int BQ = __BQ__, BK = __BK__, BD = __BD__;
    constexpr int H = __H__, KVH = __KVH__, M = __M__, L = __L__;
    constexpr bool CAUSAL = __CAUSAL__;
    constexpr int REP = H / KVH;

    const uint tid = thread_position_in_threadgroup.x;
    const uint tg  = threadgroup_position_in_grid.x;
    const uint h   = tg % H;                 // head
    const uint qt  = tg / H;                 // query tile
    const uint q0  = qt * BQ;                // first query row in this tile
    const uint hk  = h / REP;                // kv head for this query head

    threadgroup float Os[BQ * BD];
    threadgroup float PVt[BQ * BD];
    threadgroup float Ss[BQ * BK];
    threadgroup half  Ps[BQ * BK];
    threadgroup float ms[BQ], ls[BQ], cs[BQ];

    for (uint i = tid; i < BQ * BD; i += __TG__) { Os[i] = 0.0f; }
    for (uint i = tid; i < BQ; i += __TG__) { ms[i] = -INFINITY; ls[i] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Q rows for this (head, tile). Layout [1,H,M,BD] so row m of head h is
    // at ((h*M)+m)*BD.
    auto tQ = tensor<device half, dextents<int32_t,2>, tensor_inline>(
        (device half*)(q + (size_t)(h * M + q0) * BD),
        dextents<int32_t,2>(BD, BQ));
    auto tSs = tensor<threadgroup float, dextents<int32_t,2>, tensor_inline>(
        Ss, dextents<int32_t,2>(BK, BQ));
    auto tPs = tensor<threadgroup half, dextents<int32_t,2>, tensor_inline>(
        Ps, dextents<int32_t,2>(BK, BQ));
    auto tPV = tensor<threadgroup float, dextents<int32_t,2>, tensor_inline>(
        PVt, dextents<int32_t,2>(BD, BQ));

    constexpr auto dS = matmul2d_descriptor(BQ, BK, BD, false, true, false);
    constexpr auto dO = matmul2d_descriptor(BQ, BD, BK, false, false, false);
    matmul2d<dS, execution_simdgroups<4>> opS;
    matmul2d<dO, execution_simdgroups<4>> opO;

    // Highest key index any query in this tile may attend. Whole tiles past
    // it are skipped rather than computed and masked away.
    const int last_key = CAUSAL ? (int)(L - M + q0 + BQ - 1) : (int)(L - 1);

    for (int k0 = 0; k0 + BK <= L; k0 += BK) {
        if (k0 > last_key) { break; }

        auto tK = tensor<device half, dextents<int32_t,2>, tensor_inline>(
            (device half*)(k + (size_t)(hk * L + k0) * BD),
            dextents<int32_t,2>(BD, BK));
        opS.run(tQ, tK, tSs);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // One thread per query row owns that row's softmax state.
        if (tid < BQ) {
            const int qpos = CAUSAL ? (int)(L - M + q0 + tid) : (int)(L - 1);
            float rmax = -INFINITY;
            for (int j = 0; j < BK; ++j) {
                float s = Ss[tid * BK + j] * __SCALE__;
                if (CAUSAL && (k0 + j) > qpos) { s = -INFINITY; }
                Ss[tid * BK + j] = s;
                rmax = max(rmax, s);
            }
            const float m_new = max(ms[tid], rmax);
            float rsum = 0.0f;
            for (int j = 0; j < BK; ++j) {
                const float p = (Ss[tid * BK + j] == -INFINITY)
                              ? 0.0f : exp(Ss[tid * BK + j] - m_new);
                Ps[tid * BK + j] = (half)p;
                rsum += p;
            }
            const float corr = (ms[tid] == -INFINITY) ? 0.0f
                                                      : exp(ms[tid] - m_new);
            cs[tid] = corr;                 // rescale for the accumulator
            ls[tid] = ls[tid] * corr + rsum;
            ms[tid] = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tV = tensor<device half, dextents<int32_t,2>, tensor_inline>(
            (device half*)(v + (size_t)(hk * L + k0) * BD),
            dextents<int32_t,2>(BD, BK));
        opO.run(tPs, tV, tPV);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // matmul2d overwrites, so the rescale-and-add is explicit.
        for (uint i = tid; i < BQ * BD; i += __TG__) {
            Os[i] = Os[i] * cs[i / BD] + PVt[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Ragged tail: fewer than BK keys remain. Scalar, so no padding copy.
    const int tail0 = (L / BK) * BK;
    if (tail0 < L && (!CAUSAL || tail0 <= last_key)) {
        if (tid < BQ) {
            const int qpos = CAUSAL ? (int)(L - M + q0 + tid) : (int)(L - 1);
            for (int j = tail0; j < L; ++j) {
                if (CAUSAL && j > qpos) { continue; }
                float s = 0.0f;
                device const half* qp = q + (size_t)(h * M + q0 + tid) * BD;
                device const half* kp = k + (size_t)(hk * L + j) * BD;
                for (int d = 0; d < BD; ++d) { s += (float)qp[d] * (float)kp[d]; }
                s *= __SCALE__;
                const float m_new = max(ms[tid], s);
                const float corr = (ms[tid] == -INFINITY) ? 0.0f
                                                          : exp(ms[tid] - m_new);
                const float p = exp(s - m_new);
                device const half* vp = v + (size_t)(hk * L + j) * BD;
                for (int d = 0; d < BD; ++d) {
                    Os[tid * BD + d] = Os[tid * BD + d] * corr + p * (float)vp[d];
                }
                ls[tid] = ls[tid] * corr + p;
                ms[tid] = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = tid; i < BQ * BD; i += __TG__) {
        const uint r = i / BD;
        const uint c = i % BD;
        const float denom = (ls[r] > 0.0f) ? ls[r] : 1.0f;
        if (q0 + r < M) {
            out[(size_t)(h * M + q0 + r) * BD + c] = (half)(Os[i] / denom);
        }
    }
"""

_CACHE = {}


def _kernel(H, KVH, BD, M, L, causal, scale):
    key = (H, KVH, BD, M, L, causal)
    if key in _CACHE:
        return _CACHE[key]
    src = (_SRC.replace("__BQ__", str(BQ)).replace("__BK__", str(BK))
           .replace("__BD__", str(BD)).replace("__H__", str(H))
           .replace("__KVH__", str(KVH)).replace("__M__", str(M))
           .replace("__L__", str(L)).replace("__TG__", str(TG))
           .replace("__CAUSAL__", "true" if causal else "false")
           .replace("__SCALE__", f"{scale:.8f}f")
           )
    k = mx.fast.metal_kernel(
        name=f"na_prefill_{H}_{KVH}_{BD}_{int(causal)}",
        input_names=["q", "k", "v"], output_names=["out"],
        header=_HEADER, source=src, ensure_row_contiguous=True)
    _CACHE[key] = k
    return k


def attention(q, k, v, scale, causal):
    """Signature matches harness.attn_check: (q,k,v,scale,causal) -> out."""
    _, H, M, BD = q.shape
    KVH, L = k.shape[1], k.shape[2]
    n_tiles = (M + BQ - 1) // BQ
    kern = _kernel(H, KVH, BD, M, L, causal, scale)
    (out,) = kern(inputs=[q, k, v],
                  output_shapes=[(1, H, M, BD)], output_dtypes=[q.dtype],
                  grid=(TG * n_tiles * H, 1, 1), threadgroup=(TG, 1, 1))
    return out
