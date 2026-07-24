"""Seed 'Split-K A': two-dispatch flash-decode with GQA sharing.

Dispatch 1 (partials): one simdgroup per (kv_head g, partition p).
Streams that partition's K/V ONCE and serves all rep = H/KVH query
heads of group g in the same pass (the GQA-sharing win: rep x fewer
KV bytes than per-head streaming). Online softmax per head in
registers; per-key scores via simd_sum (deterministic).
Dispatch 2 (combine): one simdgroup per query head; log-sum-exp
combine of P partials. No barriers, no atomics — bit-deterministic.

Kernels are cached per (H, KVH, hd) shape family (fixed for a given
model); L is a runtime buffer (caches grow every step).
"""

import mlx.core as mx
import numpy as np

_HDR = "#include <metal_stdlib>\nusing namespace metal;\n"
P_PARTS = 128          # L partitions (parallelism for the big shape)

# one simdgroup (32 lanes) per (g, p). grid: x = 32*P, y = KVH.
# partials layout: (KVH, P, rep, hd + 2) fp32  [.., 0:hd]=acc, hd=m, hd+1=s
_PART_SRC = """
    const uint p = threadgroup_position_in_grid.x;
    const uint g = threadgroup_position_in_grid.y;
    const uint lane = thread_position_in_threadgroup.x;
    const uint L = meta[0];
    constexpr uint HD = {hd}u;
    constexpr uint REP = {rep}u;
    constexpr uint KVH = {kvh}u;
    constexpr uint P = {P}u;
    constexpr uint DL = HD / 32u;              // dims per lane
    const float scale = as_type<float>(meta[1]);

    const uint C = (L + P - 1u) / P;           // chunk size
    const uint j0 = p * C;
    const uint j1 = metal::min(L, j0 + C);

    // per-lane state: q dims + accumulators for REP heads
    float qv[REP][DL];
    float acc[REP][DL];
    float mh[REP], sh[REP];
    #pragma unroll
    for (uint h = 0; h < REP; ++h) {{
        mh[h] = -INFINITY; sh[h] = 0.0f;
        #pragma unroll
        for (uint d = 0; d < DL; ++d) {{
            qv[h][d] = (float)q[(g * REP + h) * HD + lane * DL + d];
            acc[h][d] = 0.0f;
        }}
    }}

    const device half* kg = k + (size_t)g * L * HD;
    const device half* vg = v + (size_t)g * L * HD;
    for (uint j = j0; j < j1; ++j) {{
        float kv_[DL], vv[DL];
        #pragma unroll
        for (uint d = 0; d < DL; ++d) {{
            kv_[d] = (float)kg[(size_t)j * HD + lane * DL + d];
            vv[d] = (float)vg[(size_t)j * HD + lane * DL + d];
        }}
        #pragma unroll
        for (uint h = 0; h < REP; ++h) {{
            float part = 0.0f;
            #pragma unroll
            for (uint d = 0; d < DL; ++d) part += qv[h][d] * kv_[d];
            const float score = simd_sum(part) * scale;
            const float m_new = metal::max(mh[h], score);
            const float corr = metal::exp(mh[h] - m_new);
            const float e = metal::exp(score - m_new);
            sh[h] = sh[h] * corr + e;
            #pragma unroll
            for (uint d = 0; d < DL; ++d)
                acc[h][d] = acc[h][d] * corr + e * vv[d];
            mh[h] = m_new;
        }}
    }}

    device float* out = partials
        + (size_t)((g * P + p) * REP) * (HD + 2u);
    #pragma unroll
    for (uint h = 0; h < REP; ++h) {{
        device float* oh = out + (size_t)h * (HD + 2u);
        #pragma unroll
        for (uint d = 0; d < DL; ++d) oh[lane * DL + d] = acc[h][d];
        if (lane == 0) {{ oh[HD] = mh[h]; oh[HD + 1u] = sh[h]; }}
    }}
"""

# one simdgroup per query head. grid: x = 32*H.
_COMBINE_SRC = """
    const uint head = threadgroup_position_in_grid.x;
    const uint lane = thread_position_in_threadgroup.x;
    constexpr uint HD = {hd}u;
    constexpr uint REP = {rep}u;
    constexpr uint P = {P}u;
    constexpr uint DL = HD / 32u;
    const uint g = head / REP;
    const uint h = head % REP;

    const device float* base = partials
        + (size_t)(g * P * REP + h) * (HD + 2u);

    float m = -INFINITY;
    for (uint p = 0; p < P; ++p) {{
        const float mp = base[(size_t)p * REP * (HD + 2u) + HD];
        m = metal::max(m, mp);
    }}
    float s = 0.0f;
    float o[DL];
    #pragma unroll
    for (uint d = 0; d < DL; ++d) o[d] = 0.0f;
    for (uint p = 0; p < P; ++p) {{
        const device float* pp = base + (size_t)p * REP * (HD + 2u);
        const float mp = pp[HD], sp = pp[HD + 1u];
        if (sp > 0.0f) {{
            const float w = metal::exp(mp - m);
            s += sp * w;
            #pragma unroll
            for (uint d = 0; d < DL; ++d)
                o[d] += pp[lane * DL + d] * w;
        }}
    }}
    const float inv = 1.0f / s;
    #pragma unroll
    for (uint d = 0; d < DL; ++d)
        y[(size_t)head * HD + lane * DL + d] = (half)(o[d] * inv);
"""

_kernels = {}


def _get(H, KVH, hd):
    key = (H, KVH, hd)
    if key not in _kernels:
        rep = H // KVH
        part = mx.fast.metal_kernel(
            name=f"sdpa_part_{H}_{KVH}_{hd}",
            input_names=["q", "k", "v", "meta"],
            output_names=["partials"], header=_HDR,
            source=_PART_SRC.format(hd=hd, rep=rep, kvh=KVH, P=P_PARTS))
        comb = mx.fast.metal_kernel(
            name=f"sdpa_comb_{H}_{KVH}_{hd}",
            input_names=["partials"], output_names=["y"], header=_HDR,
            source=_COMBINE_SRC.format(hd=hd, rep=rep, P=P_PARTS))
        _kernels[key] = (part, comb)
    return _kernels[key]


def sdpa_decode(q, k, v, scale):
    H, hd = q.shape[1], q.shape[3]
    KVH, L = k.shape[1], k.shape[2]
    rep = H // KVH
    part_k, comb_k = _get(H, KVH, hd)
    meta = _meta(L, scale)

    (partials,) = part_k(
        inputs=[q.reshape(-1), k.reshape(-1), v.reshape(-1), meta],
        grid=(32 * P_PARTS, KVH, 1), threadgroup=(32, 1, 1),
        output_shapes=[(KVH * P_PARTS * rep, hd + 2)],
        output_dtypes=[mx.float32])
    (y,) = comb_k(
        inputs=[partials],
        grid=(32 * H, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(1, H, 1, hd)], output_dtypes=[mx.float16])
    return y


def _meta(L, scale):
    m = np.zeros(2, dtype=np.uint32)
    m[0] = L
    m[1] = np.float32(scale).view(np.uint32)
    return mx.array(m)
