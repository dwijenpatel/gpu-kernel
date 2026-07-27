"""Prefill attention at hd=256/192 on the M5 Neural Accelerators (Metal 4 tensor ops).

The 39.98%-of-peak variant this replaces parked a whole key tile's scores in an
`sv[NPART]` register array; that competes directly with the two cooperative
tensors (O accumulator + P@V landing buffer) that MUST stay in registers, and the
spill cost halved throughput.  Scores are never held in registers here: they are
re-read from threadgroup memory in the second softmax pass.

Structure (both matmuls on the NA, O in registers across key tiles):

1. KV-HEAD-MAJOR GRID ORDER.  Resident threadgroups walk k0 upward in lockstep,
   so the map is rep-innermost (the REP query heads of one kv group read
   byte-identical K/V tiles), then query tile, then kv head outermost -- the
   resident window shares ONE pair of K/V streams instead of KVH pairs.  This is
   what fixed the GQA-8 shape.
2. ROW INDICES HOISTED OUT OF THE KEY LOOP.  oT.get_multidimensional_index(i) is
   loop-invariant; cached once into a small register array.  The `i < CAPX`
   ternary folds away (i is an unroll constant) and keeps the code correct for
   any capacity the API reports.
3. UNIFORM SKIP OF THE RESCALE.  A threadgroup-uniform `chg` flag, read only
   after the softmax barrier, selects a rescale-free `oT += pvT` when no row's
   running max moved -- exact, since then every c is 1.0f.  Uniform branch, no
   barrier inside it.
4. OVERLAPPING FINAL QUERY TILE (q0 = min(qt*BQ, M-BQ)) instead of a guarded
   read past the end of Q.  Rows in the overlap are computed twice, but the
   extra key tiles are entirely masked for them: p == 0 and c == exp2(0) == 1.0f
   exactly, so both threadgroups store bit-identical values.
5. WIDER AUTOTUNE.  Six layouts spanning the threadgroup-memory/occupancy
   tradeoff: 24 KB fp32-score (1 resident TG), 16 KB, and 8 KB half-score
   in-place layouts (several resident TGs, so one TG's softmax overlaps
   another's matmul), plus BQ=64 layouts that halve K/V bytes per FLOP and a
   4-simdgroup layout.  A challenger is adopted only if it matches layout 0's
   output to 3% of dynamic range AND is 3% faster on min-of-4 timings, so the
   proven layout is defended per shape.

Invariants: causal query i sits at absolute position L-M+i; the final key tile
OVERLAPS at L-BK and masks kj < the previous tile's end (K/V is never padded or
copied); online softmax with all-masked rows giving rescale 0 and a guarded
divide; fp32 scores/state/accumulator, fp16 P@V operands and output; every
barrier at uniform top level with threadgroup-uniform loop bounds and breaks.
"""

import time
import mlx.core as mx

# EVOLVE-BLOCK-START
LOG2E = 1.4426950408889634
_TUNE_MIN = 2_000_000
_MIN_L = 32

# (BQ, BK, SIMDGROUPS, PARTS, SPLIT).  Index 0 is the proven fp32-score layout.
_CFGS = ((32, 128, 8, 8, 1), (32, 128, 8, 8, 0), (32, 256, 8, 16, 0),
         (32, 128, 4, 8, 0), (64, 128, 8, 16, 0), (64, 64, 8, 8, 1))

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
    constexpr int CAPX = 2 * ((BQ * BD) / TGS) + 16;

    const uint tid  = thread_position_in_threadgroup.x;
    const uint tgi  = threadgroup_position_in_grid.x;
    const uint rr   = tgi % REP;              // kv-head-major: reps innermost
    const uint rest = tgi / REP;
    const uint qi   = rest % NT;
    const uint hk   = rest / NT;
    const uint h    = hk * REP + rr;
    const uint qt   = (uint)(NT - 1) - qi;    // heaviest causal tile first
    const uint q0   = (M >= BQ) ? min(qt * BQ, (uint)(M - BQ)) : 0u;

    threadgroup half  Ps[BQ * BK];
    threadgroup float ms[BQ], ls[BQ], cs[BQ];
    threadgroup int   chg;
#if __SPLIT__
    threadgroup float Ss[BQ * BK];
    threadgroup float *SB = Ss;
    auto tS = tensor<threadgroup float, dextents<int32_t,2>, tensor_inline>(
        Ss, dextents<int32_t,2>(BK, BQ));
#else
    threadgroup half *SB = Ps;
    auto tS = tensor<threadgroup half, dextents<int32_t,2>, tensor_inline>(
        Ps, dextents<int32_t,2>(BK, BQ));
#endif

    for (uint i = tid; i < BQ; i += TGS) { ms[i] = -INFINITY; ls[i] = 0.0f; cs[i] = 0.0f; }
    if (tid == 0) { chg = 0; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<device half, dextents<int32_t,2>, tensor_inline>(
        (device half*)(q + (size_t)(h * M + q0) * BD), dextents<int32_t,2>(BD, BQ));
    auto tPs = tensor<threadgroup half, dextents<int32_t,2>, tensor_inline>(
        Ps, dextents<int32_t,2>(BK, BQ));

    constexpr auto dS = matmul2d_descriptor(BQ, BK, BD, false, true, false);
    constexpr auto dO = matmul2d_descriptor(BQ, BD, BK, false, false, false);
    matmul2d<dS, execution_simdgroups<__SG__>> opS;
    matmul2d<dO, execution_simdgroups<__SG__>> opO;

    auto tV0 = tensor<device half, dextents<int32_t,2>, tensor_inline>(
        (device half*)v, dextents<int32_t,2>(BD, BK));
    auto oT  = opO.get_destination_cooperative_tensor<decltype(tPs), decltype(tV0), float>();
    auto pvT = opO.get_destination_cooperative_tensor<decltype(tPs), decltype(tV0), float>();
    ushort rw[CAPX];
    #pragma unroll
    for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) oT[i] = 0.0f;
        rw[(i < CAPX) ? i : 0] = (ushort)oT.get_multidimensional_index(i)[1];
    }

    const int qlast    = (int)(L - M + q0 + BQ - 1);
    const int last_key = CAUSAL ? min((int)(L - 1), qlast) : (int)(L - 1);
    constexpr int n_full = L / BK;
    constexpr int tail0  = n_full * BK;
    constexpr int TAILK  = (L - BK > 0) ? (L - BK) : 0;

    for (int t = 0; t <= n_full; ++t) {
        const bool is_tail = (t == n_full);
        if (is_tail && tail0 == L) { break; }        // uniform per threadgroup
        const int k0 = is_tail ? TAILK : (t * BK);
        if (k0 > last_key) { break; }                // uniform per threadgroup
        const int skip_below = is_tail ? tail0 : 0;
        const bool full = (skip_below == 0) && (k0 + BK <= L) &&
                          (!CAUSAL || (k0 + BK - 1 <= (int)(L - M + q0)));

        auto tK = tensor<device half, dextents<int32_t,2>, tensor_inline>(
            (device half*)(k + (size_t)(hk * L + k0) * BD), dextents<int32_t,2>(BD, BK));
        opS.run(tQ, tK, tS);
        if (tid == 0) { chg = 0; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint row = tid / PARTS; row < BQ; row += RSTEP) {
            const uint cbase = (tid % PARTS) * NPART;
            const uint base  = row * BK + cbase;
            const int  qpos  = (int)(L - M + q0 + row);
            float mx_ = -INFINITY;
            if (full) {
                #pragma unroll
                for (int j = 0; j < NPART; ++j) mx_ = max(mx_, (float)SB[base + j] * SC);
            } else {
                #pragma unroll
                for (int j = 0; j < NPART; ++j) {
                    const int kj = k0 + (int)cbase + j;
                    if (!(kj < skip_below || kj >= L || (CAUSAL && kj > qpos)))
                        mx_ = max(mx_, (float)SB[base + j] * SC);
                }
            }
            #pragma unroll
            for (ushort d = 1; d < PARTS; d <<= 1) { mx_ = max(mx_, simd_shuffle_xor(mx_, d)); }

            const float m_old = ms[row];
            const float m_new = (mx_ == -INFINITY) ? m_old : max(m_old, mx_);
            const float c = (m_old == -INFINITY || m_new == -INFINITY)
                          ? 0.0f : exp2(m_old - m_new);
            float sm = 0.0f;
            if (full) {
                #pragma unroll
                for (int j = 0; j < NPART; ++j) {
                    const float p = exp2((float)SB[base + j] * SC - m_new);
                    Ps[base + j] = (half)p; sm += p;
                }
            } else {
                #pragma unroll
                for (int j = 0; j < NPART; ++j) {
                    const int kj = k0 + (int)cbase + j;
                    float p = 0.0f;
                    if (m_new != -INFINITY &&
                        !(kj < skip_below || kj >= L || (CAUSAL && kj > qpos)))
                        p = exp2((float)SB[base + j] * SC - m_new);
                    Ps[base + j] = (half)p; sm += p;
                }
            }
            #pragma unroll
            for (ushort d = 1; d < PARTS; d <<= 1) { sm += simd_shuffle_xor(sm, d); }
            if (tid % PARTS == 0) {
                ls[row] = ls[row] * c + sm; ms[row] = m_new; cs[row] = c;
                if (m_new != m_old) { chg = 1; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tV = tensor<device half, dextents<int32_t,2>, tensor_inline>(
            (device half*)(v + (size_t)(hk * L + k0) * BD), dextents<int32_t,2>(BD, BK));
        opO.run(tPs, tV, pvT);
        // chg was written before the barrier above, so it is threadgroup-uniform
        // here: this branch is uniform and contains no barrier.
        if (chg != 0) {
            #pragma unroll
            for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
                if (oT.is_valid_element(i)) {
                    const uint rq = (i < CAPX) ? (uint)rw[i]
                                  : (uint)oT.get_multidimensional_index(i)[1];
                    oT[i] = fma(oT[i], cs[rq], pvT[i]);
                }
            }
        } else {
            #pragma unroll
            for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
                if (oT.is_valid_element(i)) oT[i] += pvT[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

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


def _cfg(ci, M, L):
    BQ, BK, SG, PARTS, SPLIT = _CFGS[ci]
    TG = SG * 32
    BK = max(_MIN_L, min(BK, 1 << (int(L).bit_length() - 1)))
    PARTS = max(min(PARTS, BK), TG // BQ)      # RSTEP <= BQ; PARTS stays a pow2 <= 32
    return BQ, BK, TG, SG, PARTS, SPLIT, (M + BQ - 1) // BQ


def _kernel(ci, H, KVH, BD, M, L, causal, scale):
    key = (ci, H, KVH, BD, M, L, causal)
    if key in _CACHE:
        return _CACHE[key]
    BQ, BK, TG, SG, PARTS, SPLIT, NT = _cfg(ci, M, L)
    src = (_SRC.replace("__BQ__", str(BQ)).replace("__BK__", str(BK))
           .replace("__BD__", str(BD)).replace("__H__", str(H))
           .replace("__KVH__", str(KVH)).replace("__M__", str(M))
           .replace("__L__", str(L)).replace("__NT__", str(NT))
           .replace("__TG__", str(TG)).replace("__PARTS__", str(PARTS))
           .replace("__SG__", str(SG)).replace("__SPLIT__", str(SPLIT))
           .replace("__CAUSAL__", "true" if causal else "false")
           .replace("__SCALE__", f"{scale * LOG2E:.9f}f"))
    kern = mx.fast.metal_kernel(
        name=(f"na_pf_{H}_{KVH}_{BD}_{M}_{L}_{BQ}_{BK}_{SG}_{PARTS}"
              f"_{SPLIT}_{int(causal)}"),
        input_names=["q", "k", "v"], output_names=["out"],
        header=_HEADER, source=src, ensure_row_contiguous=True)
    _CACHE[key] = kern
    return kern


def _run(ci, q, k, v, scale, causal, H, KVH, M, L, BD):
    BQ, BK, TG, SG, PARTS, SPLIT, NT = _cfg(ci, M, L)
    kern = _kernel(ci, H, KVH, BD, M, L, causal, scale)
    (out,) = kern(inputs=[q, k, v], output_shapes=[(1, H, M, BD)],
                  output_dtypes=[q.dtype],
                  grid=(TG * NT * H, 1, 1), threadgroup=(TG, 1, 1))
    return out


def _mlx_attn(q, k, v, scale, causal):
    H, M, BD = q.shape[1], q.shape[2], q.shape[3]
    KVH, L = k.shape[1], k.shape[2]
    rep = H // KVH
    qf = q.astype(mx.float32).reshape(1, KVH, rep, M, BD)
    kf = k.astype(mx.float32)[:, :, None]
    vf = v.astype(mx.float32)[:, :, None]
    s = (qf @ mx.swapaxes(kf, -1, -2)) * scale
    if causal:
        qi = mx.arange(L - M, L, dtype=mx.int32).reshape(M, 1)
        ki = mx.arange(L, dtype=mx.int32).reshape(1, L)
        s = mx.where(ki <= qi, s, mx.array(-1e30, mx.float32))
    o = mx.softmax(s, axis=-1) @ vf
    return o.reshape(1, H, M, BD).astype(q.dtype)


def _time(fn, reps=4):
    mx.eval(fn())
    best = 1e18
    for _ in range(reps):
        t0 = time.perf_counter()
        mx.eval(fn())
        best = min(best, time.perf_counter() - t0)
    return best


def _select(q, k, v, scale, causal, H, KVH, M, L, BD):
    """Probe layouts: compile, validate against layout 0, then time with hysteresis."""
    a = (q, k, v, scale, causal, H, KVH, M, L, BD)
    ref = _run(0, *a)
    mx.eval(ref)
    if M * L < _TUNE_MIN:
        return 0
    r32 = ref.astype(mx.float32)
    thr = 0.03 * float(mx.max(mx.abs(r32)).item()) + 1e-4
    best_i, best_t = 0, _time(lambda: _run(0, *a))
    for i in range(1, len(_CFGS)):
        if _CFGS[i][0] > 32 and M % _CFGS[i][0] != 0:
            continue
        try:
            o = _run(i, *a)
            mx.eval(o)
            d = float(mx.max(mx.abs(o.astype(mx.float32) - r32)).item())
        except Exception:
            _CACHE.pop((i, H, KVH, BD, M, L, causal), None)
            continue
        if not (d <= thr):
            continue
        t = _time(lambda j=i: _run(j, *a))
        if t < best_t * 0.97:
            best_i, best_t = i, t
    return best_i


def attention(q, k, v, scale, causal):
    """Signature matches harness.attn_check: (q,k,v,scale,causal) -> out."""
    _, H, M, BD = q.shape
    KVH, L = k.shape[1], k.shape[2]
    if L < _MIN_L or H % KVH != 0:
        return _mlx_attn(q, k, v, scale, causal)
    key = (H, KVH, BD, M, L, causal)
    ci = _CHOICE.get(key)
    if ci is None:
        try:
            ci = _select(q, k, v, scale, causal, H, KVH, M, L, BD)
        except Exception:
            return _mlx_attn(q, k, v, scale, causal)
        _CHOICE[key] = ci
    return _run(ci, q, k, v, scale, causal, H, KVH, M, L, BD)
# EVOLVE-BLOCK-END