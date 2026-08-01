"""Chunked gated delta rule as purpose-built Metal kernels (WIP seed).

Architecture ported from vLLM's vendored flash-linear-attention Triton
kernels (third_party/flash_linear_attention/ops/): FIVE small kernels,
each parallel over (head, chunk), only the state scan sequential —
not one fused monster. Each kernel is unit-tested against intermediates
extracted from seeds/ops_correct_0p34.py, which passes the full gate.

Math (verified in the ops seed; state S is (Dv, Dk), gate g scalar/head):
  chunk c of size C, decay G_i = exp(cumsum log g)_i, a_i = G_C/G_i,
  A_ij   = beta_i (G_i/G_j) k_i.k_j            (j < i, strictly lower)
  X      = (I+A)^{-1} [v*beta | k*beta*G]      (solve, both RHS at once)
  U, W   = X[:, :Dv], X[:, Dv:]
  S_next = G_C * S - (aW)^T k S ... expressed as S @ Mc + Bc with
           Mc = G_C I - kc^T(aW)  ... (see K4)   [ops seed: S@Mcm+Bcm]
  y      = (q*G) @ S_start^T + tril(Dm*qk, incl diag) @ U

Kernel plan:
  K1  build A, kb=(k*beta*G), vb=(v*beta)      [NAX kk^T + elementwise]
  K2  solve + W,U = T@[vb|kb]                  [block substitution + NAX]
  K4  sequential scan -> Sall, state_out       [NAX, loop chunks inside]
  K5  outputs                                  [NAX]
Decay vectors (G, a, Gc) are tiny and stay in MLX glue.
"""

import mlx.core as mx

BT = 64                      # chunk length
DK = DV = 128                # qwen3.6-35b GDN head dims

_HEADER = """
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;
using namespace mpp::tensor_ops;
"""

# K1: one threadgroup per (vhead*chunk). Inputs are pre-arranged
# contiguous (VH, N, BT, D) bf16 for k/v, (VH, N, BT) fp32 for beta/G.
# Outputs: A (VH,N,BT,BT) fp32, kb/vb (VH,N,BT,D) bf16.
_K1_SRC = """
    constexpr int C = 64, D = 128;
    const uint gidx = threadgroup_position_in_grid.x;   // vhead*N + chunk
    const uint tid  = thread_position_in_threadgroup.x; // 128 threads

    threadgroup float As[C * C];

    auto tK = tensor<device bfloat, dextents<int32_t,2>, tensor_inline>(
        (device bfloat*)(k + (size_t)gidx * C * D), dextents<int32_t,2>(D, C));
    auto tA = tensor<threadgroup float, dextents<int32_t,2>, tensor_inline>(
        As, dextents<int32_t,2>(C, C));
    constexpr auto dS = matmul2d_descriptor(C, C, D, false, true, false);
    matmul2d<dS, execution_simdgroups<4>> op;
    op.run(tK, tK, tA);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device float* Lg = LG + (size_t)gidx * C;
    const device float* Gv = G + (size_t)gidx * C;
    const device float* Bv = beta + (size_t)gidx * C;
    // A_ij = beta_i * exp(LG_i - LG_j) * (k_i . k_j), strictly lower.
    // The DIFFERENCE is bounded (<= 0); the exponentiated cumulative G
    // underflows fp32 to zero under strong decay, and a 0/0 ratio said 0
    // where the truth is exp(-5). That single substitution was a
    // deterministic 2.3 percent of output error.
    for (uint e = tid; e < C * C; e += 128) {
        const uint i = e / C, j = e % C;
        float val = 0.0f;
        if (j < i) {
            val = Bv[i] * exp(Lg[i] - Lg[j]) * As[e];
        }
        A[(size_t)gidx * C * C + e] = val;
        Ab[(size_t)gidx * C * C + e] = (bfloat)val;
    }
    // kb = k * beta * G ; vb = v * beta   (row-scaled copies, bf16 out)
    for (uint e = tid; e < C * D; e += 128) {
        const uint r = e / D;
        const size_t base = (size_t)gidx * C * D + e;
        kb[base] = (float)k[base] * Bv[r] * Gv[r];
        vb[base] = (float)v[base] * Bv[r];
    }
"""

_CACHE = {}


def _kernel(name, src, inputs, outputs):
    key = name
    if key not in _CACHE:
        _CACHE[key] = mx.fast.metal_kernel(
            name=name, input_names=inputs, output_names=outputs,
            header=_HEADER, source=src, ensure_row_contiguous=True)
    return _CACHE[key]


def k1_build(k_c, v_c, beta_c, G_c, LG_c):
    """k_c, v_c: (VH, N, BT, D) bf16; beta_c, G_c: (VH, N, BT) fp32.
    Returns A (VH,N,BT,BT) fp32, kb, vb (VH,N,BT,D) bf16."""
    VH, N = k_c.shape[0], k_c.shape[1]
    kern = _kernel("gdn_k1", _K1_SRC, ["k", "v", "beta", "G", "LG"],
                   ["A", "Ab", "kb", "vb"])
    A, Ab, kb, vb = kern(
        inputs=[k_c, v_c, beta_c, G_c, LG_c],
        output_shapes=[(VH, N, BT, BT), (VH, N, BT, BT),
                       (VH, N, BT, DK), (VH, N, BT, DV)],
        output_dtypes=[mx.float32, mx.bfloat16, mx.float32, mx.float32],
        grid=(128 * VH * N, 1, 1), threadgroup=(128, 1, 1))
    return A, Ab, kb, vb


# K2: solve (I+A)X = [vb|kb] by forward substitution, per (vhead, chunk).
# A is strictly lower with unit diagonal, so x_r = R_r - sum_{j<r} A_rj x_j.
# Columns are independent: 128 threads own 2 columns each of the 256-wide
# RHS; rows run serially. A is staged once in threadgroup bf16 (8 KB);
# each thread keeps its two columns in registers (2x64 fp32 = manageable)
# -- no, registers would be 128 floats/thread: columns live in threadgroup
# fp32, processed in two 128-column halves (64x128 fp32 = 16 KB half).
_K2_SRC = """
    constexpr int C = 64, D = 128, Q = 64, BB = 16, NB = 4;
    const uint gidx = threadgroup_position_in_grid.x;
    const uint tid  = thread_position_in_threadgroup.x;   // 128 threads

    threadgroup bfloat Xs[C * Q];      // 8 KB  RHS quarter (operand!)
    threadgroup float F[NB * BB * BB]; // 4 KB  diag-block inverses
    threadgroup float T1[BB * Q];      // 4 KB  off-diag product (dest)
    threadgroup bfloat Ac[BB * 3 * BB];// 1.5 KB compact A strip
    threadgroup float P[BB * BB];      // 1 KB  Neumann scratch
    threadgroup float Pq[BB * BB];     // 1 KB

    const device float* Ad = A + (size_t)gidx * C * C;

    // F_b = (I + A_bb)^{-1} by Neumann with squaring: square FIRST,
    // then F += F @ Psq (multiplying by pre-squared P gives (I+P)^2,
    // the wrong series -- cost 4.7 percent of state before this note).
    for (uint b = 0; b < NB; ++b) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < BB * BB; e += 128) {
            const uint i = e / BB, j = e % BB;
            const float a = Ad[(b * BB + i) * C + b * BB + j];
            P[e] = -a;
            F[b * BB * BB + e] = (i == j ? 1.0f : 0.0f) - a;
        }
        for (uint it = 0; it < 3; ++it) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = tid; e < BB * BB; e += 128) {
                const uint i = e / BB, j = e % BB;
                float aq = 0.0f;
                for (uint m = 0; m < BB; ++m) {
                    aq += P[i * BB + m] * P[m * BB + j];
                }
                Pq[e] = aq;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = tid; e < BB * BB; e += 128) {
                const uint i = e / BB, j = e % BB;
                float af = 0.0f;
                for (uint m = 0; m < BB; ++m) {
                    af += F[b * BB * BB + i * BB + m] * Pq[m * BB + j];
                }
                T1[e] = af;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = tid; e < BB * BB; e += 128) {
                P[e] = Pq[e];
                F[b * BB * BB + e] += T1[e];
            }
        }
    }

    auto tT1 = tensor<threadgroup float, dextents<int32_t,2>, tensor_inline>(
        T1, dextents<int32_t,2>(Q, BB));
    constexpr auto d16 = matmul2d_descriptor(BB, Q, BB, false, false, false);
    constexpr auto d32 = matmul2d_descriptor(BB, Q, 2 * BB, false, false, false);
    constexpr auto d48 = matmul2d_descriptor(BB, Q, 3 * BB, false, false, false);
    matmul2d<d16, execution_simdgroups<4>> op16;
    matmul2d<d32, execution_simdgroups<4>> op32;
    matmul2d<d48, execution_simdgroups<4>> op48;

    for (uint qtr = 0; qtr < 4; ++qtr) {
        const device float* R = (qtr < 2 ? vb : kb) + (size_t)gidx * C * D
                                 + (qtr % 2) * Q;
        device float* Of = (qtr < 2 ? Uf : Wf) + (size_t)gidx * C * D
                           + (qtr % 2) * Q;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < C * Q; e += 128) {
            Xs[e] = (bfloat)R[(e / Q) * D + (e % Q)];
        }
        for (uint b = 0; b < NB; ++b) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (b > 0) {
                // Extents ARE the stride for tensor_inline: operand views
                // must match the descriptor's dims exactly, or the op
                // consumes rows the algorithm has not solved yet. The
                // A strip is compact-copied; the solved X rows are
                // contiguous so an exact-extent view suffices.
                const uint K = b * BB;
                for (uint e = tid; e < BB * K; e += 128) {
                    Ac[e] = (bfloat)Ad[(b * BB + e / K) * C + (e % K)];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto tX = tensor<threadgroup bfloat, dextents<int32_t,2>,
                                 tensor_inline>(
                    Xs, dextents<int32_t,2>(Q, K));
                if (b == 1) {
                    auto tA = tensor<threadgroup bfloat, dextents<int32_t,2>,
                                     tensor_inline>(
                        Ac, dextents<int32_t,2>(BB, BB));
                    op16.run(tA, tX, tT1);
                } else if (b == 2) {
                    auto tA = tensor<threadgroup bfloat, dextents<int32_t,2>,
                                     tensor_inline>(
                        Ac, dextents<int32_t,2>(2 * BB, BB));
                    op32.run(tA, tX, tT1);
                } else {
                    auto tA = tensor<threadgroup bfloat, dextents<int32_t,2>,
                                     tensor_inline>(
                        Ac, dextents<int32_t,2>(3 * BB, BB));
                    op48.run(tA, tX, tT1);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            // X_b = F_b @ (R_b - T1). T1 is READ here by every thread
            // while being the natural staging target -- that is a race
            // (and it survived one full rewrite unseen, because the W
            // quarters' T1 is decay-flattened and hid it). Stage in
            // registers: each thread owns 8 of the 1024 elements.
            float accs[8];
            for (uint e = tid, n = 0; e < BB * Q; e += 128, ++n) {
                const uint i = e / Q, c = e % Q;
                float acc = 0.0f;
                for (uint m = 0; m < BB; ++m) {
                    const float rhs = (float)Xs[(b * BB + m) * Q + c]
                                      - (b > 0 ? T1[m * Q + c] : 0.0f);
                    acc += F[b * BB * BB + i * BB + m] * rhs;
                }
                accs[n] = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = tid, n = 0; e < BB * Q; e += 128, ++n) {
                Xs[(b * BB + e / Q) * Q + e % Q] = (bfloat)accs[n];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < C * Q; e += 128) {
            Of[(e / Q) * D + (e % Q)] = (float)Xs[e];
            if (qtr >= 2) {
                W[(size_t)gidx * C * D + (e / Q) * D + (qtr % 2) * Q
                  + (e % Q)] = Xs[e];
            }
        }
    }
"""


def k2_solve(A, Ab, vb, kb):
    """Returns Uf, Wf fp32 and W bf16 = (I+A)^{-1} [vb | kb]."""
    VH, N = A.shape[0], A.shape[1]
    kern = _kernel("gdn_k2", _K2_SRC, ["A", "Ab", "vb", "kb"],
                   ["Uf", "Wf", "W"])
    Uf, Wf, W = kern(
        inputs=[A, Ab, vb, kb],
        output_shapes=[(VH, N, BT, DV), (VH, N, BT, DK), (VH, N, BT, DK)],
        output_dtypes=[mx.float32, mx.float32, mx.bfloat16],
        grid=(128 * VH * N, 1, 1), threadgroup=(128, 1, 1))
    return Uf, Wf, W


# K2b: a-scaled copies for the scan. a_i = Gc/G_i per row; aW, aU feed K4.
# (K5 needs W, U unscaled, so these are separate outputs, not in-place.)
_K2B_SRC = """
    constexpr int C = 64, D = 128;
    const uint gidx = threadgroup_position_in_grid.x;
    const uint tid  = thread_position_in_threadgroup.x;
    const device float* Lg = LG + (size_t)gidx * C;
    const float LGc = Lg[C - 1];
    for (uint e = tid; e < C * D; e += 128) {
        const uint r = e / D, d = e % D;
        const float a = exp(LGc - Lg[r]);
        const size_t base = (size_t)gidx * C * D + e;
        aW[base] = (bfloat)((float)W[base] * a);
        // aU stored TRANSPOSED (D rows x C cols): the scan's row-tile
        // needs a contiguous (RT x C) slice as a NAX operand, and
        // extents-are-strides makes a column slice of the natural
        // layout inexpressible.
        aUT[(size_t)gidx * C * D + (size_t)d * C + r] =
            (bfloat)((float)U[base] * a);
    }
"""


def k2b_scale(W, U, LG):
    VH, N = W.shape[0], W.shape[1]
    kern = _kernel("gdn_k2b", _K2B_SRC, ["W", "U", "LG"], ["aW", "aUT"])
    aW, aUT = kern(inputs=[W, U, LG],
                  output_shapes=[(VH, N, BT, DK), (VH, N, DV, BT)],
                  output_dtypes=[mx.bfloat16, mx.bfloat16],
                  grid=(128 * VH * N, 1, 1), threadgroup=(128, 1, 1))
    return aW, aUT


# K4: the sequential scan. Grid: (VH * 4) groups, each owning 32 rows of
# the (Dv=128, Dk=128) state; chunks run serially inside the kernel.
# Per chunk: Sall[c] = S; P = S @ aW_c^T; S = Gc*S - P @ kc + aU_c^T @ kc
# (the last term sliced to this group's 32 state rows = aU columns).
# Threadgroup: S 32x128 fp32 (16 KB) + P 32x64 fp32 (8 KB) = 24 KB.
_K4_SRC = """
    constexpr int C = 64, D = 128, RT = 32;
    const uint gidx = threadgroup_position_in_grid.x;  // vh*4 + rowtile
    const uint vh   = gidx / 4;
    const uint rt   = gidx % 4;                        // rows rt*32..+32
    const uint tid  = thread_position_in_threadgroup.x;
    const uint NCH  = Tlen[0] / C;

    threadgroup float  Ss[RT * D];     // 16 KB state tile fp32
    threadgroup bfloat Sb[RT * D];     // 8 KB  bf16 operand copy
    threadgroup bfloat Pb[RT * C];     // 4 KB  P = S @ aW^T (operand)

    for (uint e = tid; e < RT * D; e += 128) {
        Ss[e] = state_in[(size_t)vh * D * D + (rt * RT + e / D) * D + e % D];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tS16 = tensor<threadgroup bfloat, dextents<int32_t,2>, tensor_inline>(
        Sb, dextents<int32_t,2>(D, RT));
    auto tPb = tensor<threadgroup bfloat, dextents<int32_t,2>, tensor_inline>(
        Pb, dextents<int32_t,2>(C, RT));
    constexpr auto dP = matmul2d_descriptor(RT, C, D, false, true, false);
    constexpr auto dS = matmul2d_descriptor(RT, D, C, false, false, false);
    matmul2d<dP, execution_simdgroups<4>> opP;
    matmul2d<dS, execution_simdgroups<4>> opS;

    for (uint c = 0; c < NCH; ++c) {
        const size_t cb = ((size_t)vh * NCH + c);
        for (uint e = tid; e < RT * D; e += 128) {
            const float sv = Ss[e];
            Sall[cb * D * D + (rt * RT + e / D) * D + e % D] = (bfloat)sv;
            Sb[e] = (bfloat)sv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tAW = tensor<device bfloat, dextents<int32_t,2>, tensor_inline>(
            (device bfloat*)(aW + cb * C * D), dextents<int32_t,2>(D, C));
        opP.run(tS16, tAW, tPb);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // S = Gc*S - P @ kc + aUT-slice @ kc, both products (RT,D,K=C)
        // via cooperative destinations of the SAME op (same layout, so
        // elementwise combination through index mapping is exact).
        auto tKc = tensor<device bfloat, dextents<int32_t,2>, tensor_inline>(
            (device bfloat*)(k + cb * C * D), dextents<int32_t,2>(D, C));
        auto tAU = tensor<device bfloat, dextents<int32_t,2>, tensor_inline>(
            (device bfloat*)(aUT + cb * C * D + (size_t)rt * RT * C),
            dextents<int32_t,2>(C, RT));
        auto c1 = opS.get_destination_cooperative_tensor<
            decltype(tPb), decltype(tKc), float>();
        auto c2 = opS.get_destination_cooperative_tensor<
            decltype(tAU), decltype(tKc), float>();
        opS.run(tPb, tKc, c1);
        opS.run(tAU, tKc, c2);
        const float Gc = Gcs[(size_t)vh * NCH + c];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint16_t i = 0; i < c1.get_capacity(); ++i) {
            if (c1.is_valid_element(i)) {
                auto ids = c1.get_multidimensional_index(i);
                const uint e = (uint)ids[1] * D + (uint)ids[0];
                Ss[e] = Gc * Ss[e] - c1[i] + c2[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint e = tid; e < RT * D; e += 128) {
        state_out[(size_t)vh * D * D + (rt * RT + e / D) * D + e % D] = Ss[e];
    }
"""


def k4_scan(aW, aUT, kc, Gcs, state_in, Tlen):
    """Returns Sall (VH,N,DV,DK) bf16 start-states and state_out fp32."""
    VH, N = aW.shape[0], aW.shape[1]
    kern = _kernel("gdn_k4", _K4_SRC,
                   ["aW", "aUT", "k", "Gcs", "state_in", "Tlen"],
                   ["Sall", "state_out"])
    Sall, state_out = kern(
        inputs=[aW, aUT, kc, Gcs, state_in, Tlen],
        output_shapes=[(VH, N, DV, DK), (VH, DV, DK)],
        output_dtypes=[mx.bfloat16, mx.float32],
        grid=(128 * VH * 4, 1, 1), threadgroup=(128, 1, 1))
    return Sall, state_out


# K5: outputs. Per (vh, chunk): y = qg @ Sall_c^T + tril_incl(Dm*qk) @ U_c.
# qg = q * G is prepared in glue (one elementwise op). Dm from G ratios.
_K4B_SRC = """
    constexpr int C = 64, D = 128, HV = 64;
    const uint gidx = threadgroup_position_in_grid.x;
    const size_t cb = (size_t)gidx;
    const uint tid = thread_position_in_threadgroup.x;

    threadgroup float Yh[C * HV];      // 16 KB

    auto tW = tensor<device bfloat, dextents<int32_t,2>, tensor_inline>(
        (device bfloat*)(W + cb * C * D), dextents<int32_t,2>(D, C));
    auto tYh = tensor<threadgroup float, dextents<int32_t,2>, tensor_inline>(
        Yh, dextents<int32_t,2>(HV, C));
    constexpr auto dY = matmul2d_descriptor(C, HV, D, false, true, false);
    matmul2d<dY, execution_simdgroups<4>> opY;

    for (uint h = 0; h < 2; ++h) {
        auto tS = tensor<device bfloat, dextents<int32_t,2>, tensor_inline>(
            (device bfloat*)(Sall + cb * D * D + (size_t)h * HV * D),
            dextents<int32_t,2>(D, HV));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        opY.run(tW, tS, tYh);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < C * HV; e += 128) {
            const uint r = e / HV, col = e % HV;
            const size_t o = cb * C * D + r * D + h * HV + col;
            const float u = Uf[o] - Yh[e];
            Up[o] = (bfloat)u;
        }
    }
"""


def k4b_correct(W, Sall, Uf):
    VH, N = W.shape[0], W.shape[1]
    kern = _kernel("gdn_k4b", _K4B_SRC, ["W", "Sall", "Uf"], ["Up"])
    (Up,) = kern(inputs=[W, Sall, Uf],
                 output_shapes=[(VH, N, BT, DV)],
                 output_dtypes=[mx.bfloat16],
                 grid=(128 * VH * N, 1, 1), threadgroup=(128, 1, 1))
    return Up


_K5_SRC = """
    constexpr int C = 64, D = 128, HV = 64;
    const uint gidx = threadgroup_position_in_grid.x;
    const uint tid  = thread_position_in_threadgroup.x;
    const size_t cb = (size_t)gidx;

    threadgroup bfloat QK[C * C];      // 8 KB, masked in place (operand)
    threadgroup float  Yh[C * HV];     // 16 KB

    auto tQ = tensor<device bfloat, dextents<int32_t,2>, tensor_inline>(
        (device bfloat*)(q + cb * C * D), dextents<int32_t,2>(D, C));
    auto tK = tensor<device bfloat, dextents<int32_t,2>, tensor_inline>(
        (device bfloat*)(k + cb * C * D), dextents<int32_t,2>(D, C));
    auto tQK = tensor<threadgroup bfloat, dextents<int32_t,2>, tensor_inline>(
        QK, dextents<int32_t,2>(C, C));
    constexpr auto dQK = matmul2d_descriptor(C, C, D, false, true, false);
    matmul2d<dQK, execution_simdgroups<4>> opQK;
    opQK.run(tQ, tK, tQK);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device float* Lg = LG + (size_t)gidx * C;
    const device float* Gv = G + (size_t)gidx * C;
    for (uint e = tid; e < C * C; e += 128) {
        const uint i = e / C, j = e % C;
        QK[e] = (bfloat)((j <= i)
            ? (float)QK[e] * exp(Lg[i] - Lg[j]) : 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tYh = tensor<threadgroup float, dextents<int32_t,2>, tensor_inline>(
        Yh, dextents<int32_t,2>(HV, C));
    constexpr auto dY = matmul2d_descriptor(C, HV, D, false, true, false);
    constexpr auto dI = matmul2d_descriptor(C, HV, C, false, false, false);
    matmul2d<dY, execution_simdgroups<4>> opY;
    matmul2d<dI, execution_simdgroups<4>> opI;

    for (uint h = 0; h < 2; ++h) {
        auto tS = tensor<device bfloat, dextents<int32_t,2>, tensor_inline>(
            (device bfloat*)(Sall + cb * D * D + (size_t)h * HV * D),
            dextents<int32_t,2>(D, HV));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        opY.run(tQ, tS, tYh);
        // intra term as a coop-dest matmul (no 64-deep hand loop):
        // Up half is (C x HV) at row stride D
        auto tUp = tensor<device bfloat, dextents<int32_t,2>, tensor_inline>(
            (device bfloat*)(U + cb * C * D + h * HV), dextents<int32_t,2>(D, C));
        auto iT = opI.get_destination_cooperative_tensor<
            decltype(tQK), decltype(tUp), float>();
        opI.run(tQK, tUp, iT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint16_t i = 0; i < iT.get_capacity(); ++i) {
            if (iT.is_valid_element(i)) {
                auto ids = iT.get_multidimensional_index(i);
                const uint r = (uint)ids[1], col = (uint)ids[0];
                y[cb * C * D + r * D + h * HV + col] =
                    (bfloat)(Gv[r] * Yh[r * HV + col] + iT[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""


def k5_out(qc, kc, G, LG, Sall, Up):
    VH, N = qc.shape[0], qc.shape[1]
    kern = _kernel("gdn_k5", _K5_SRC,
                   ["q", "k", "G", "LG", "Sall", "U"], ["y"])
    (y,) = kern(inputs=[qc, kc, G, LG, Sall, Up],
                output_shapes=[(VH, N, BT, DV)],
                output_dtypes=[mx.bfloat16],
                grid=(128 * VH * N, 1, 1), threadgroup=(128, 1, 1))
    return y


def gdn_chunk(q, k, v, g, beta, state):
    """Full pipeline. Shapes match eval_core's contract:
    q,k (1,T,Hk,Dk) bf16; v (1,T,Hv,Dv) bf16; g fp32 (1,T,Hv);
    beta (1,T,Hv) bf16; state (1,Hv,Dv,Dk) fp32."""
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[2], v.shape[3]
    rep = Hv // Hk
    pad = (-T) % BT
    if pad:
        z = lambda a, val=0.0: mx.pad(a, [(0, 0), (0, pad)] +
                                      [(0, 0)] * (a.ndim - 2),
                                      constant_values=val)
        q, k, v, beta = z(q), z(k), z(v), z(beta)
        g = z(g, 1.0)
    Tp = T + pad
    N = Tp // BT
    f32 = mx.float32

    def heads(x, H):
        return x.transpose(0, 2, 1, 3).reshape(H, N, BT, x.shape[3])

    kh = mx.repeat(k.transpose(0, 2, 1, 3), rep, 1) if rep > 1 else \
        k.transpose(0, 2, 1, 3)
    qh = mx.repeat(q.transpose(0, 2, 1, 3), rep, 1) if rep > 1 else \
        q.transpose(0, 2, 1, 3)
    kc = kh.reshape(Hv, N, BT, Dk).astype(mx.bfloat16)
    qc = qh.reshape(Hv, N, BT, Dk).astype(mx.bfloat16)
    vc = heads(v, Hv).astype(mx.bfloat16)
    gc = g.transpose(0, 2, 1).reshape(Hv, N, BT).astype(f32)
    bc = beta.transpose(0, 2, 1).reshape(Hv, N, BT).astype(f32)
    LG = mx.cumsum(mx.log(mx.maximum(gc, 1e-30)), axis=-1)
    G = mx.exp(LG)
    Gcs = G[..., -1]

    A, Ab, kb, vb = k1_build(kc, vc, bc, G, LG)
    Uf, Wf, W = k2_solve(A, Ab, vb, kb)
    aW, aUT = k2b_scale(W, Uf, LG)
    Tlen = mx.array([Tp], dtype=mx.uint32)
    Sall, state_out = k4_scan(aW, aUT, kc, Gcs.reshape(-1),
                              state[0].astype(f32), Tlen)
    Up = k4b_correct(W, Sall, Uf)
    y = k5_out(qc, kc, G, LG, Sall, Up)

    y = y.reshape(Hv, Tp, Dv)[:, :T, :].transpose(1, 0, 2)[None]
    return y.astype(mx.bfloat16), state_out[None]
