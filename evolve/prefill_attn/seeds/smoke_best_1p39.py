"""Campaign #3: prefill attention at hd=256 on the Neural Accelerators.

WHY THIS SHAPE OF KERNEL. MLX has no fused prefill attention kernel at
hd=256; the call falls back to two `mx.matmul` invocations plus a
softmax. That fallback is not naive, which is the trap: those matmuls run
on the Neural Accelerators at up to 15.4 TFLOPS, so it already reaches
44% of ceiling. A fused kernel on the general-purpose ALUs was built and
measured at 0.37x against it. Fusing into slower silicon loses. So this
kernel fuses ON the NA path, using Metal 4 tensor ops for both matmuls.

THE TILING IS FORCED, NOT CHOSEN. matmul2d OVERWRITES its destination —
there is no accumulate-into-threadgroup mode — so O needs its own buffer
plus a separate landing buffer for each P@V product. O is held in
REGISTERS as a cooperative tensor (survives across op.run() calls),
which is what buys BQ=32 instead of 8: threadgroup memory only has to
hold the BQ*BK score/probability tiles (24 KB of a 32 KB budget).

BARRIER BUDGET. The first version of this kernel used a threadgroup-
memory scratch pass (pmax[]/psum[] arrays) to reduce each row's softmax
statistics across the PARTS=4 threads that cooperate on it, costing 4
barriers per key tile just for that reduction (6 barriers/tile total).
Since PARTS divides evenly into a 32-lane SIMD-group and a row's 4
threads never straddle a SIMD-group boundary (row = tid/PARTS keeps the
low bits of tid, which is exactly what simd_shuffle_xor toggles), that
whole reduction can be done with in-register SIMD-group butterfly
shuffles instead: zero barriers for the reduction itself. That drops the
per-tile barrier count from 6 to 3 (post-matmul, pre-P@V, end-of-tile),
which matters most on shapes with many query/key tiles per head (e.g.
the GQA-8 M1024/L16384 shape), where sync overhead was previously both
a throughput tax and a source of run-to-run variance.

CORRECTNESS DETAILS THAT ARE EASY TO GET WRONG. Causal masking with q
shorter than k means query i sits at absolute position L-M+i, so it
attends keys 0..L-M+i, not 0..i. Ragged key tails are masked rather than
padded, because padding K and V would copy them and copying the KV cache
is precisely the mistake that cost this project a 2x regression once
already.
"""

import mlx.core as mx

# EVOLVE-BLOCK-START
BQ, BK = 32, 128
PARTS = 4                      # threads cooperating on each query row's softmax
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
    const uint h   = tg % H;
    const uint qt  = tg / H;
    const uint q0  = qt * BQ;
    const uint hk  = h / REP;

    threadgroup float Ss[BQ * BK];
    threadgroup half  Ps[BQ * BK];
    threadgroup float ms[BQ], ls[BQ], cs[BQ];

    for (uint i = tid; i < BQ; i += __TG__) { ms[i] = -INFINITY; ls[i] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<device half, dextents<int32_t,2>, tensor_inline>(
        (device half*)(q + (size_t)(h * M + q0) * BD),
        dextents<int32_t,2>(BD, BQ));
    auto tSs = tensor<threadgroup float, dextents<int32_t,2>, tensor_inline>(
        Ss, dextents<int32_t,2>(BK, BQ));
    auto tPs = tensor<threadgroup half, dextents<int32_t,2>, tensor_inline>(
        Ps, dextents<int32_t,2>(BK, BQ));

    constexpr auto dS = matmul2d_descriptor(BQ, BK, BD, false, true, false);
    constexpr auto dO = matmul2d_descriptor(BQ, BD, BK, false, false, false);
    matmul2d<dS, execution_simdgroups<4>> opS;
    matmul2d<dO, execution_simdgroups<4>> opO;

    // O lives in REGISTERS. matmul2d overwrites its destination, so the
    // running accumulator and each P@V product are separate cooperative
    // tensors and the rescale-and-add is explicit. Keeping both off
    // threadgroup memory is what buys the larger query tile.
    auto tV0 = tensor<device half, dextents<int32_t,2>, tensor_inline>(
        (device half*)v, dextents<int32_t,2>(BD, BK));
    auto oT  = opO.get_destination_cooperative_tensor<decltype(tPs), decltype(tV0), float>();
    auto pvT = opO.get_destination_cooperative_tensor<decltype(tPs), decltype(tV0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < oT.get_capacity(); ++i)
        if (oT.is_valid_element(i)) oT[i] = 0.0f;

    const int last_key = CAUSAL ? (int)(L - M + q0 + BQ - 1) : (int)(L - 1);
    const int n_full   = L / BK;
    const int tail0    = n_full * BK;

    // row/part/qpos are the same on every tile iteration (they depend only
    // on tid and q0), so compute them once outside the loop rather than
    // every tile.
    const uint row  = tid / __PARTS__;
    const uint part = tid % __PARTS__;
    const uint c0   = part * (BK / __PARTS__);
    const uint c1   = c0 + (BK / __PARTS__);
    const int qpos  = CAUSAL ? (int)(L - M + q0 + row) : (int)(L - 1);

    // Ragged tails are handled by making the final tile OVERLAP the previous
    // one, starting at L-BK, and masking the keys it already counted. That
    // keeps every read in bounds without padding K and V, which would copy
    // the KV cache.
    for (int t = 0; t <= n_full; ++t) {
        const bool is_tail = (t == n_full);
        if (is_tail && tail0 == L) { break; }
        const int k0 = is_tail ? (L - BK) : (t * BK);
        if (k0 > last_key) { break; }
        const int skip_below = is_tail ? tail0 : 0;

        auto tK = tensor<device half, dextents<int32_t,2>, tensor_inline>(
            (device half*)(k + (size_t)(hk * L + k0) * BD),
            dextents<int32_t,2>(BD, BK));
        opS.run(tQ, tK, tSs);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Per-row softmax reduction across __PARTS__ threads via SIMD-group
        // butterfly shuffles rather than a threadgroup-memory scratch pass.
        // __PARTS__ divides 32 evenly and a row's threads never straddle a
        // SIMD-group boundary (row = tid/__PARTS__ is invariant under the
        // low-bit toggles simd_shuffle_xor performs), so this needs no
        // threadgroup_barrier at all: what was 4 barriers (partial-max
        // write, reduce, partial-sum write, reduce) is now zero.
        float mx_ = -INFINITY;
        for (uint j = c0; j < c1; ++j) {
            float sv = Ss[row * BK + j] * __SCALE__;
            const int kj = k0 + (int)j;
            if (kj < skip_below || (CAUSAL && kj > qpos)) { sv = -INFINITY; }
            Ss[row * BK + j] = sv;
            mx_ = max(mx_, sv);
        }
        for (uint sh = 1; sh < __PARTS__; sh <<= 1) {
            mx_ = max(mx_, simd_shuffle_xor(mx_, sh));
        }

        const float m_old = ms[row];
        const float m_new = (mx_ == -INFINITY) ? m_old : max(m_old, mx_);
        const float resc  = (m_old == -INFINITY || m_new == -INFINITY)
                           ? 0.0f : exp(m_old - m_new);

        float sm = 0.0f;
        for (uint j = c0; j < c1; ++j) {
            const float sv = Ss[row * BK + j];
            const float pv = (sv == -INFINITY || m_new == -INFINITY)
                            ? 0.0f : exp(sv - m_new);
            Ps[row * BK + j] = (half)pv;
            sm += pv;
        }
        for (uint sh = 1; sh < __PARTS__; sh <<= 1) {
            sm += simd_shuffle_xor(sm, sh);
        }

        // Every one of the __PARTS__ threads for this row now holds the
        // identical fully-reduced (mx_, sm) pair, so only one needs to
        // publish it to threadgroup memory for the O-rescale step below
        // (whose cooperative-tensor fragments don't line up with rows).
        if (part == 0) {
            ms[row] = m_new;
            ls[row] = ls[row] * resc + sm;
            cs[row] = resc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tV = tensor<device half, dextents<int32_t,2>, tensor_inline>(
            (device half*)(v + (size_t)(hk * L + k0) * BD),
            dextents<int32_t,2>(BD, BK));
        opO.run(tPs, tV, pvT);
        #pragma unroll
        for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
            if (oT.is_valid_element(i)) {
                auto ids = oT.get_multidimensional_index(i);   // ids[1] is the row
                oT[i] = oT[i] * cs[ids[1]] + pvT[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Written element-wise rather than with cT.store(): the accumulator is
    // fp32 and the output is fp16, and store() has no converting overload.
    // get_multidimensional_index gives (col, row) so the address is direct.
    #pragma unroll
    for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) {
            auto ids = oT.get_multidimensional_index(i);
            const uint r = (uint)ids[1], c = (uint)ids[0];
            if (q0 + r < M) {
                const float d = (ls[r] > 0.0f) ? ls[r] : 1.0f;
                out[(size_t)(h * M + q0 + r) * BD + c] = (half)(oT[i] / d);
            }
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
           .replace("__L__", str(L)).replace("__TG__", str(TG)).replace("__PARTS__", str(PARTS))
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
# EVOLVE-BLOCK-END