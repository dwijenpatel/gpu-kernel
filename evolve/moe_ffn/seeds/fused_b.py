"""Seed 'Design B': two fused custom Metal dispatches.

Dispatch 1 (gateup): one simdgroup per (expert-slot j, row f) computes
BOTH the gate and up dots over D in a single weight pass and writes
h[j,f] = silu(g)*u directly — g and u never touch memory.
Dispatch 2 (down): one simdgroup per output d accumulates
sum_j probs[j] * dot(down[e_j, d, :], h[j, :]) — the k-expert
reduction happens in-register; no (k, D) intermediate.

Q4 layout (from mlx quantized.h): 8 nibbles per uint32, low nibble
first along the input dim; per-64-group fp16 scale s and bias b;
group dot = s * sum(q*x) + b * sum(x).
"""

import mlx.core as mx

GROUP = 64
BITS = 4

_HDR = "#include <metal_stdlib>\nusing namespace metal;\n"

# one simdgroup (32 threads) per (j, f). grid: x = 32*F, y = k.
_GATEUP_SRC = """
    const uint f = threadgroup_position_in_grid.x;
    const uint j = threadgroup_position_in_grid.y;
    const uint lane = thread_position_in_threadgroup.x;
    const uint F = {F}u;
    const uint D = {D}u;
    const uint NW = D / 8u;          // uint32 words per row
    const uint e = idx[j];

    const device uint32_t* wg = gate_w + (size_t)(e * F + f) * NW;
    const device uint32_t* wu = up_w   + (size_t)(e * F + f) * NW;
    const device {T}* sg = gate_s + (size_t)(e * F + f) * (D / 64u);
    const device {T}* bg = gate_b + (size_t)(e * F + f) * (D / 64u);
    const device {T}* su = up_s   + (size_t)(e * F + f) * (D / 64u);
    const device {T}* bu = up_b   + (size_t)(e * F + f) * (D / 64u);

    float accg = 0.0f, accu = 0.0f;
    for (uint p = lane; p < NW; p += 32u) {{
        const uint g8 = p / 8u;                 // quant group of this word
        uint32_t vg = wg[p], vu = wu[p];
        float qg = 0.0f, qu = 0.0f, xs = 0.0f;
        const uint base = p * 8u;
        #pragma unroll
        for (uint n = 0; n < 8u; ++n) {{
            const float xv = (float)x[base + n];
            xs += xv;
            qg += xv * (float)((vg >> (4u * n)) & 0xFu);
            qu += xv * (float)((vu >> (4u * n)) & 0xFu);
        }}
        accg += (float)sg[g8] * qg + (float)bg[g8] * xs;
        accu += (float)su[g8] * qu + (float)bu[g8] * xs;
    }}
    const float g = simd_sum(accg);
    const float u = simd_sum(accu);
    if (lane == 0) {{
        const float hval = (g / (1.0f + metal::exp(-g))) * u;   // silu(g)*u
        h[j * F + f] = ({T})hval;
    }}
"""

# one simdgroup per output d. grid: x = 32*D.
_DOWN_SRC = """
    const uint d = threadgroup_position_in_grid.x;
    const uint lane = thread_position_in_threadgroup.x;
    const uint D = {D}u;
    const uint F = {F}u;
    const uint NW = F / 8u;
    const uint K = kk[0];

    float acc = 0.0f;
    for (uint j = 0; j < K; ++j) {{
        const uint e = idx[j];
        const device uint32_t* wd = down_w + (size_t)(e * D + d) * NW;
        const device {T}* sd = down_s + (size_t)(e * D + d) * (F / 64u);
        const device {T}* bd = down_b + (size_t)(e * D + d) * (F / 64u);
        const device {T}* hj = h + j * F;
        float part = 0.0f;
        for (uint p = lane; p < NW; p += 32u) {{
            const uint g8 = p / 8u;
            uint32_t v = wd[p];
            float q = 0.0f, hs = 0.0f;
            const uint base = p * 8u;
            #pragma unroll
            for (uint n = 0; n < 8u; ++n) {{
                const float hv = (float)hj[base + n];
                hs += hv;
                q += hv * (float)((v >> (4u * n)) & 0xFu);
            }}
            part += (float)sd[g8] * q + (float)bd[g8] * hs;
        }}
        acc += (float)probs[j] * part;
    }}
    const float yd = simd_sum(acc);
    if (lane == 0) y[d] = ({T})yd;
"""


def _build_kernels(D, F, T="half"):  # noqa: D103 — per (D,F,dtype)
    gateup = mx.fast.metal_kernel(
        name=f"fused_gateup_{D}_{F}_{T}",
        input_names=["x", "gate_w", "gate_s", "gate_b",
                     "up_w", "up_s", "up_b", "idx"],
        output_names=["h"],
        header=_HDR,
        source=_GATEUP_SRC.format(D=D, F=F, T=T),
    )
    down = mx.fast.metal_kernel(
        name=f"fused_down_{D}_{F}_{T}",
        input_names=["h", "down_w", "down_s", "down_b",
                     "idx", "probs", "kk"],
        output_names=["y"],
        header=_HDR,
        source=_DOWN_SRC.format(F=F, D=D, T=T),
    )
    return gateup, down


def prepare(gate, up, down):
    E, F = gate[1].shape[0], gate[1].shape[1]
    D = down[1].shape[1]
    dt = gate[1].dtype
    T = "bfloat" if dt == mx.bfloat16 else "half"
    return dict(gate=gate, up=up, down=down, E=E, F=F, D=D, dtype_mx=dt,
                kernels=_build_kernels(D, F, T))


def moe_ffn(x, state, idx, probs):
    gate, up, down = state["gate"], state["up"], state["down"]
    F, D = state["F"], state["D"]
    gateup_k, down_k = state["kernels"]
    k = idx.shape[-1]
    idx_flat = idx.reshape(-1)

    (h,) = gateup_k(
        inputs=[x.reshape(-1), gate[0], gate[1], gate[2],
                up[0], up[1], up[2], idx_flat],
        grid=(32 * F, k, 1), threadgroup=(32, 1, 1),
        output_shapes=[(k, F)], output_dtypes=[state["dtype_mx"]])

    kk = mx.array([k], dtype=mx.uint32)
    (y,) = down_k(
        inputs=[h, down[0], down[1], down[2], idx_flat,
                probs.reshape(-1), kk],
        grid=(32 * D, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(1, 1, D)], output_dtypes=[state["dtype_mx"]])
    return y
