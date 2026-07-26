"""Prefill attention at hd=256/192 on the M5 Neural Accelerators (Metal 4 tensor ops).

Changes vs the previous best (all aimed at the H-large / M<<L regime, where the
kernel was occupancy- and barrier-limited rather than NA-limited):

1. WIDER THREADGROUP, HALF THE REGISTERS.  The O accumulator and the P@V landing
   buffer are cooperative tensors of BQ*BD fp32 = 8192 floats.  Spread over 128
   threads that is 2*64 = 128 fp32 registers per thread, which is exactly the
   point where an Apple core stops being able to keep more than one threadgroup
   resident.  Running the same tile with execution_simdgroups<8> / 256 threads
   halves it to 2*32 = 64, roughly doubling resident threads per core so one
   threadgroup's softmax overlaps another's matmul.  (A 4-simdgroup variant is
   kept and auto-selected if the 8-simdgroup form fails to compile anywhere.)

2. SIX BARRIERS PER KEY TILE -> THREE.  The per-row softmax reductions used
   threadgroup scratch + barriers.  The PARTS lanes that cooperate on a row are
   contiguous and PARTS divides 32, so they always live in one simdgroup: the max
   and sum reductions become simd_shuffle_xor butterflies with no barrier and no
   scratch at all.  The masked scores also stay in registers between the two
   softmax passes instead of round-tripping through threadgroup memory.

3. exp2 WITH THE SCALE PRE-FOLDED.  scale*log2e is folded into the score scaling,
   so every softmax exponential is a single hardware exp2 and the running max is
   carried in log2 units (rescale = exp2(m_old-m_new)).

4. UNIFORM FAST PATH FOR FULLY-VISIBLE TILES.  Whether a key tile needs any mask
   at all depends only on (k0, q0, L, M) - uniform per threadgroup - so the
   common interior tile runs a branch-free load/scale/max loop.

5. HEAVIEST QUERY TILE FIRST.  Causal work per query tile grows with the tile
   index; dispatching in reverse (LPT order) leaves only cheap tiles in the tail.

Correctness invariants preserved from the seed: causal means query i sits at
absolute position L-M+i; ragged key tails OVERLAP at L-BK and mask keys below the
previous tile end (never pad/copy the KV cache); ragged M guards the stores;
online softmax with the all-masked row handled as rescale 0 / divide guard; fp32
scores, softmax state and O accumulator, fp16 P@V operands and output.
"""

import mlx.core as mx

# EVOLVE-BLOCK-START
BQ = 32
LOG2E = 1.4426950408889634

# (simdgroups, threadgroup size, PARTS) - probed in order, first that compiles wins.
_VARIANTS = ((8, 256, 8), (4, 128, 8))

_HEADER = """
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;
using namespace mpp::tensor_ops;
"""

_SRC = """
    constexpr int BQ = __BQ__, BK = __BK__, BD = __BD__;
    constexpr int H = __H__, KVH = __KVH__, M = __M__, L = __L__;
    constexpr int TGS = __TG__, PARTS = __PARTS__, NT = __NT__;
    constexpr bool CAUSAL = __CAUSAL__;
    constexpr int REP = H / KVH;
    constexpr int NPART = BK / PARTS;
    constexpr int RSTEP = TGS / PARTS;
    constexpr float SC = __SCALE__;

    const uint tid = thread_position_in_threadgroup.x;
    const uint tgi = threadgroup_position_in_grid.x;
    const uint h   = tgi % H;
    const uint qt  = (uint)(NT - 1) - (tgi / H);   // heaviest causal tile first
    const uint q0  = qt * BQ;
    const uint hk  = h / REP;

    threadgroup float Ss[BQ * BK];
    threadgroup half  Ps[BQ * BK];
    threadgroup float ms[BQ], ls[BQ], cs[BQ];

    for (uint i = tid; i < BQ; i += TGS) { ms[i] = -INFINITY; ls[i] = 0.0f; cs[i] = 0.0f; }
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
    matmul2d<dS, execution_simdgroups<__SG__>> opS;
    matmul2d<dO, execution_simdgroups<__SG__>> opO;

    // O lives in REGISTERS; matmul2d overwrites its destination, so the running
    // accumulator and each P@V product are separate cooperative tensors and the
    // rescale-and-add is explicit.
    auto tV0 = tensor<device half, dextents<int32_t,2>, tensor_inline>(
        (device half*)v, dextents<int32_t,2>(BD, BK));
    auto oT  = opO.get_destination_cooperative_tensor<decltype(tPs), decltype(tV0), float>();
    auto pvT = opO.get_destination_cooperative_tensor<decltype(tPs), decltype(tV0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < oT.get_capacity(); ++i)
        if (oT.is_valid_element(i)) oT[i] = 0.0f;

    const int last_key = CAUSAL ? (int)(L - M + q0 + BQ - 1) : (int)(L - 1);
    constexpr int n_full = L / BK;
    constexpr int tail0  = n_full * BK;
    constexpr int TAILK  = (L - BK > 0) ? (L - BK) : 0;

    for (int t = 0; t <= n_full; ++t) {
        const bool is_tail = (t == n_full);
        if (is_tail && tail0 == L) { break; }          // uniform per threadgroup
        const int k0 = is_tail ? TAILK : (t * BK);
        if (k0 > last_key) { break; }                  // uniform per threadgroup
        const int skip_below = is_tail ? tail0 : 0;
        const bool full = (skip_below == 0) && (k0 + BK <= L) &&
                          (!CAUSAL || (k0 + BK - 1 <= (int)(L - M + q0)));

        auto tK = tensor<device half, dextents<int32_t,2>, tensor_inline>(
            (device half*)(k + (size_t)(hk * L + k0) * BD),
            dextents<int32_t,2>(BD, BK));
        opS.run(tQ, tK, tSs);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- online softmax: PARTS contiguous lanes per row, simd butterflies.
        for (uint row = tid / PARTS; row < BQ; row += RSTEP) {
            const uint cbase = (tid % PARTS) * NPART;
            const int  qpos  = (int)(L - M + q0 + row);
            float sv[NPART];
            float mx_ = -INFINITY;
            if (full) {
                #pragma unroll
                for (int j = 0; j < NPART; ++j) {
                    const float s = Ss[row * BK + cbase + j] * SC;
                    sv[j] = s; mx_ = max(mx_, s);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < NPART; ++j) {
                    float s = Ss[row * BK + cbase + j] * SC;
                    const int kj = k0 + (int)cbase + j;
                    if (kj < skip_below || kj >= L || (CAUSAL && kj > qpos)) { s = -INFINITY; }
                    sv[j] = s; mx_ = max(mx_, s);
                }
            }
            #pragma unroll
            for (ushort d = 1; d < PARTS; d <<= 1) { mx_ = max(mx_, simd_shuffle_xor(mx_, d)); }

            const float m_old = ms[row];
            const float m_new = (mx_ == -INFINITY) ? m_old : max(m_old, mx_);
            const float c = (m_old == -INFINITY || m_new == -INFINITY)
                          ? 0.0f : exp2(m_old - m_new);
            float sm = 0.0f;
            #pragma unroll
            for (int j = 0; j < NPART; ++j) {
                const float p = (sv[j] == -INFINITY || m_new == -INFINITY)
                              ? 0.0f : exp2(sv[j] - m_new);
                Ps[row * BK + cbase + j] = (half)p;
                sm += p;
            }
            #pragma unroll
            for (ushort d = 1; d < PARTS; d <<= 1) { sm += simd_shuffle_xor(sm, d); }
            if (tid % PARTS == 0) { ls[row] = ls[row] * c + sm; ms[row] = m_new; cs[row] = c; }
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

    // Element-wise store: the accumulator is fp32, the output fp16, and
    // cooperative_tensor.store() has no converting overload.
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
_CHOICE = {}


def _bk_for(L):
    if L >= 128:
        return 128
    if L >= 64:
        return 64
    return 32


def _kernel(vi, H, KVH, BD, M, L, causal, scale, BK, NT):
    key = (vi, H, KVH, BD, M, L, causal)
    if key in _CACHE:
        return _CACHE[key]
    sg, tg, parts = _VARIANTS[vi]
    parts = min(parts, BK)
    src = (_SRC.replace("__BQ__", str(BQ)).replace("__BK__", str(BK))
           .replace("__BD__", str(BD)).replace("__H__", str(H))
           .replace("__KVH__", str(KVH)).replace("__M__", str(M))
           .replace("__L__", str(L)).replace("__NT__", str(NT))
           .replace("__TG__", str(tg)).replace("__PARTS__", str(parts))
           .replace("__SG__", str(sg))
           .replace("__CAUSAL__", "true" if causal else "false")
           .replace("__SCALE__", f"{scale * LOG2E:.9f}f"))
    kern = mx.fast.metal_kernel(
        name=f"na_prefill_v{vi}_{H}_{KVH}_{BD}_{BK}_{int(causal)}",
        input_names=["q", "k", "v"], output_names=["out"],
        header=_HEADER, source=src, ensure_row_contiguous=True)
    _CACHE[key] = kern
    return kern


def _run(vi, q, k, v, scale, causal, H, KVH, M, L, BD, BK, NT):
    sg, tg, parts = _VARIANTS[vi]
    kern = _kernel(vi, H, KVH, BD, M, L, causal, scale, BK, NT)
    (out,) = kern(inputs=[q, k, v],
                  output_shapes=[(1, H, M, BD)], output_dtypes=[q.dtype],
                  grid=(tg * NT * H, 1, 1), threadgroup=(tg, 1, 1))
    return out


def attention(q, k, v, scale, causal):
    """Signature matches harness.attn_check: (q,k,v,scale,causal) -> out."""
    _, H, M, BD = q.shape
    KVH, L = k.shape[1], k.shape[2]
    BK = _bk_for(L)
    NT = (M + BQ - 1) // BQ
    ck = (H, KVH, BD, M, L, causal)
    vi = _CHOICE.get(ck, -1)
    if vi >= 0:
        return _run(vi, q, k, v, scale, causal, H, KVH, M, L, BD, BK, NT)
    # First use of this shape: probe variants once, forcing compilation so a
    # tensor-ops configuration the toolchain rejects falls back instead of dying.
    for cand in range(len(_VARIANTS)):
        try:
            out = _run(cand, q, k, v, scale, causal, H, KVH, M, L, BD, BK, NT)
            mx.eval(out)
            _CHOICE[ck] = cand
            return out
        except Exception:
            _CACHE.pop((cand, H, KVH, BD, M, L, causal), None)
    _CHOICE[ck] = len(_VARIANTS) - 1
    return _run(len(_VARIANTS) - 1, q, k, v, scale, causal, H, KVH, M, L, BD, BK, NT)
# EVOLVE-BLOCK-END
