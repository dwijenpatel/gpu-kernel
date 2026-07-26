"""Prefill attention at hd=256/192 on the M5 Neural Accelerators (Metal 4 tensor_ops).

Changes over the seed, in order of expected impact:

1. THREADGROUP LINEARIZATION (the gqa8 fix). The seed mapped
   h = tg % H, qt = tg / H, so every concurrently-resident wave of
   threadgroups spanned ALL heads at one query tile -> up to KVH distinct
   K/V streams live at once, each re-streaming a multi-MB prefix. At
   H32/KV4 that is 4 streams per wave. Swapping to qt = tg % NT,
   h = tg / NT makes a wave cover many query tiles of ONE head, i.e. ONE
   K/V stream, and every threadgroup in the wave hits the same K/V tile at
   the same time. Same total work, ~KVH-fold less K/V traffic per wave.

2. BARRIERS 6 -> 2 PER KEY TILE. The per-row softmax partials live in the
   same simdgroup (PARTS consecutive lanes, PARTS | 32), so the two cross-
   part reductions become simd_shuffle_xor trees with no threadgroup
   traffic and no barrier. The running (m, l) then never need to round-trip
   through threadgroup memory at all -- each thread keeps its own copy in
   registers, identical across the PARTS lanes of its row by construction.
   Only `cs` (needed by the O-rescale loop, which is indexed by cooperative-
   tensor row, not by tid/PARTS) still goes through threadgroup memory.

3. exp -> exp2 with the log2(e) folded into the scale. Softmax is invariant
   to the exponential base as long as numerator and denominator agree, and
   exp2 is the native instruction.

4. Ragged-M safety: the final query tile now OVERLAPS at M-BQ, exactly like
   the existing key-tail trick, instead of reading Q rows past the head.
   The overlapped rows are recomputed bit-identically (fully-masked key
   tiles contribute rescale factor exp2(0)==1 and a P@V of exact zeros), so
   the duplicate stores are benign and determinism is preserved.
"""

import mlx.core as mx

# EVOLVE-BLOCK-START
TG = 128                       # threadgroup size == 4 simdgroups
LOG2E = 1.4426950408889634

_HEADER = """
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;
using namespace mpp::tensor_ops;
"""

_SRC = """
    constexpr int BQ = __BQ__, BK = __BK__, BD = __BD__;
    constexpr int H = __H__, M = __M__, L = __L__;
    constexpr int NT = __NT__, PARTS = __PARTS__, REP = __REP__;
    constexpr bool CAUSAL = __CAUSAL__;
    constexpr int CPP = BK / PARTS;

    const uint tid = thread_position_in_threadgroup.x;
    const uint tg  = threadgroup_position_in_grid.x;
    const uint qt  = tg % NT;          // query tile varies FASTEST: one K/V
    const uint h   = tg / NT;          // stream per resident wave
    const uint hk  = h / REP;

    const int q0r = (int)(qt * BQ);
    const int q0t = (q0r + BQ > M) ? (M - BQ) : q0r;   // overlap final tile
    const int q0  = (q0t < 0) ? 0 : q0t;

    threadgroup float Ss[BQ * BK];
    threadgroup half  Ps[BQ * BK];
    threadgroup float cs[BQ], lrow[BQ];

    const uint row  = tid / PARTS;
    const uint part = tid % PARTS;
    const uint c0   = part * CPP;
    const int  qpos = CAUSAL ? (L - M + q0 + (int)row) : (L - 1);

    float m_run = -INFINITY;
    float l_run = 0.0f;

    auto tQ = tensor<device half, dextents<int32_t,2>, tensor_inline>(
        (device half*)(q + (size_t)((int)h * M + q0) * BD),
        dextents<int32_t,2>(BD, BQ));
    auto tSs = tensor<threadgroup float, dextents<int32_t,2>, tensor_inline>(
        Ss, dextents<int32_t,2>(BK, BQ));
    auto tPs = tensor<threadgroup half, dextents<int32_t,2>, tensor_inline>(
        Ps, dextents<int32_t,2>(BK, BQ));

    constexpr auto dS = matmul2d_descriptor(BQ, BK, BD, false, true, false);
    constexpr auto dO = matmul2d_descriptor(BQ, BD, BK, false, false, false);
    matmul2d<dS, execution_simdgroups<4>> opS;
    matmul2d<dO, execution_simdgroups<4>> opO;

    // O accumulator and the P@V landing buffer both live in REGISTERS.
    // matmul2d overwrites its destination, so the rescale-and-add is explicit.
    auto tV0 = tensor<device half, dextents<int32_t,2>, tensor_inline>(
        (device half*)v, dextents<int32_t,2>(BD, BK));
    auto oT  = opO.get_destination_cooperative_tensor<decltype(tPs), decltype(tV0), float>();
    auto pvT = opO.get_destination_cooperative_tensor<decltype(tPs), decltype(tV0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < oT.get_capacity(); ++i)
        if (oT.is_valid_element(i)) oT[i] = 0.0f;

    const int last_key = CAUSAL ? (L - M + q0 + BQ - 1) : (L - 1);
    const int n_full   = L / BK;
    const int tail0    = n_full * BK;

    for (int t = 0; t <= n_full; ++t) {
        const bool is_tail = (t == n_full);
        if (is_tail && tail0 == L) { break; }
        const int k0 = is_tail ? (L - BK) : (t * BK);
        if (k0 > last_key) { break; }
        const int skip_below = is_tail ? tail0 : 0;

        auto tK = tensor<device half, dextents<int32_t,2>, tensor_inline>(
            (device half*)(k + (size_t)((int)hk * L + k0) * BD),
            dextents<int32_t,2>(BD, BK));
        opS.run(tQ, tK, tSs);
        threadgroup_barrier(mem_flags::mem_threadgroup);   // B1: Ss ready

        // ---- fused softmax pass: mask+max, shuffle-reduce, exp2+sum, shuffle-reduce
        float mx_ = -INFINITY;
        #pragma unroll
        for (uint j = c0; j < c0 + CPP; ++j) {
            float sv = Ss[row * BK + j] * __SCALE2__;
            const int kj = k0 + (int)j;
            if (kj < skip_below || (CAUSAL && kj > qpos)) { sv = -INFINITY; }
            Ss[row * BK + j] = sv;
            mx_ = max(mx_, sv);
        }
        #pragma unroll
        for (int s = 1; s < PARTS; s *= 2)
            mx_ = max(mx_, simd_shuffle_xor(mx_, (ushort)s));

        const float m_new = max(m_run, mx_);
        const float cf    = (m_run == -INFINITY) ? 0.0f : exp2(m_run - m_new);
        const bool  dead  = (m_new == -INFINITY);

        float sm = 0.0f;
        #pragma unroll
        for (uint j = c0; j < c0 + CPP; ++j) {
            const float pv = dead ? 0.0f : exp2(Ss[row * BK + j] - m_new);
            Ps[row * BK + j] = (half)pv;
            sm += pv;
        }
        #pragma unroll
        for (int s = 1; s < PARTS; s *= 2)
            sm += simd_shuffle_xor(sm, (ushort)s);

        l_run = l_run * cf + sm;
        m_run = m_new;
        if (part == 0) { cs[row] = cf; }
        threadgroup_barrier(mem_flags::mem_threadgroup);   // B2: Ps + cs ready

        auto tV = tensor<device half, dextents<int32_t,2>, tensor_inline>(
            (device half*)(v + (size_t)((int)hk * L + k0) * BD),
            dextents<int32_t,2>(BD, BK));
        opO.run(tPs, tV, pvT);
        #pragma unroll
        for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
            if (oT.is_valid_element(i)) {
                auto ids = oT.get_multidimensional_index(i);   // ids[1] is the row
                oT[i] = oT[i] * cs[ids[1]] + pvT[i];
            }
        }
        // No trailing barrier: the next iteration's B1 sits between opO's
        // read of Ps and the next write of Ps/cs, and opS writes only Ss.
    }

    if (part == 0) { lrow[row] = l_run; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) {
            auto ids = oT.get_multidimensional_index(i);
            const int r = (int)ids[1], c = (int)ids[0];
            if (q0 + r < M) {
                const float dv = (lrow[r] > 0.0f) ? lrow[r] : 1.0f;
                out[(size_t)((int)h * M + q0 + r) * BD + c] = (half)(oT[i] / dv);
            }
        }
    }
"""

_CACHE = {}


def _cfg(M, L):
    """Tile shape. bq <= M so the overlapped final query tile is always in
    bounds; bk <= L so the overlapped final key tile is too."""
    if M >= 32:
        bq = 32
    elif M >= 16:
        bq = 16
    else:
        bq = 8
    bk = 16
    for cand in (128, 64, 32, 16):
        if L >= cand:
            bk = cand
            break
    parts = TG // bq
    if parts > bk:
        parts = bk
    return bq, bk, parts


def _kernel(H, KVH, BD, M, L, causal, scale):
    key = (H, KVH, BD, M, L, causal, round(float(scale), 8))
    if key in _CACHE:
        return _CACHE[key]
    bq, bk, parts = _cfg(M, L)
    nt = (M + bq - 1) // bq
    src = (_SRC
           .replace("__BQ__", str(bq)).replace("__BK__", str(bk))
           .replace("__BD__", str(BD)).replace("__H__", str(H))
           .replace("__M__", str(M)).replace("__L__", str(L))
           .replace("__NT__", str(nt)).replace("__PARTS__", str(parts))
           .replace("__REP__", str(H // KVH))
           .replace("__CAUSAL__", "true" if causal else "false")
           .replace("__SCALE2__", f"{float(scale) * LOG2E:.9f}f"))
    name = f"na_pf_{H}_{KVH}_{BD}_{bq}_{bk}_{parts}_{nt}_{L}_{int(causal)}"
    kern = mx.fast.metal_kernel(
        name=name, input_names=["q", "k", "v"], output_names=["out"],
        header=_HEADER, source=src, ensure_row_contiguous=True)
    _CACHE[key] = (kern, nt)
    return _CACHE[key]


def attention(q, k, v, scale, causal):
    """(1,H,M,hd) x (1,KVH,L,hd) -> (1,H,M,hd); causal = last M of L."""
    _, H, M, BD = q.shape
    KVH, L = k.shape[1], k.shape[2]
    kern, nt = _kernel(H, KVH, BD, M, L, bool(causal), scale)
    (out,) = kern(inputs=[q, k, v],
                  output_shapes=[(1, H, M, BD)], output_dtypes=[q.dtype],
                  grid=(TG * nt * H, 1, 1), threadgroup=(TG, 1, 1))
    return out
# EVOLVE-BLOCK-END
