"""Harness v2: Neural Accelerator input-format probe (Metal 4 tensor ops).

Answers, by measurement, what the census could not:
- which matmul2d input-format combos run at NA rate vs ALU rate
- whether int8 / int4b (packed 4-bit) right-operands reach full NA speed
  (they are first-class types in MPPTensorOpsMatMul2d.h; fp8 does NOT
  exist anywhere in the 17F109 toolchain — ruled out at the API level)
- whether tensor ops are reachable from mx.fast.metal_kernel (YES —
  tensor_inline has an in-shader raw constructor from device pointer +
  extents, so no host-side MTLTensor binding is needed; verified exact
  vs mx.matmul)

Every kernel is validated against an MLX fp32 reference before timing.

Run:   uv run python -m census.na_probe          # full: tile sweep + formats
Smoke: uv run python -m census.na_probe --smoke
"""

import mlx.core as mx

from harness.timing import time_kernel

HEADER = """
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""

# One kernel per (formats, tile) config. A: MxK row-major (extent0=K),
# B: KxN row-major (extent0=N), C: MxN (extent0=N). Grid: threadgroup
# (x,y) covers a TN x TM output tile with SG simdgroups.
SOURCE = """
    constexpr int M = {M}, N = {N}, K = {K};
    auto tA = tensor<device {la}, dextents<int32_t, 2>, tensor_inline>(
        (device {la}*)A, dextents<int32_t, 2>(K, M));
    auto tB = tensor<device {ra}, dextents<int32_t, 2>, tensor_inline>(
        (device {rstore}*)B, dextents<int32_t, 2>(N, K));
    auto tC = tensor<device {da}, dextents<int32_t, 2>, tensor_inline>(
        C, dextents<int32_t, 2>(N, M));

    constexpr auto desc = matmul2d_descriptor(
        {TM}, {TN}, static_cast<int>(dynamic_extent), false, false, {relaxed});
    matmul2d<desc, execution_simdgroups<{SG}>> op;

    auto mA = tA.slice(0, static_cast<int>(threadgroup_position_in_grid.y) * {TM});
    auto mB = tB.slice(static_cast<int>(threadgroup_position_in_grid.x) * {TN}, 0);
    auto mC = tC.slice(static_cast<int>(threadgroup_position_in_grid.x) * {TN},
                       static_cast<int>(threadgroup_position_in_grid.y) * {TM});
    op.run(mA, mB, mC);
"""

# Cooperative-tensor variant: matmul into registers, in-register epilogue
# (2x+1), store. Proves the fused-epilogue path (softmax/activations) is
# reachable. NOTE: header comments show get_mask()/"#pragma unroll full";
# the real API is is_valid_element() and plain "#pragma unroll".
COOP_SOURCE = """
    constexpr int M = {M}, N = {N}, K = {K};
    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half*)A, dextents<int32_t, 2>(K, M));
    auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half*)B, dextents<int32_t, 2>(N, K));
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C, dextents<int32_t, 2>(N, M));
    constexpr auto desc = matmul2d_descriptor(
        64, 32, static_cast<int>(dynamic_extent), false, false, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, static_cast<int>(threadgroup_position_in_grid.y) * 64);
    auto mB = tB.slice(static_cast<int>(threadgroup_position_in_grid.x) * 32, 0);
    auto mC = tC.slice(static_cast<int>(threadgroup_position_in_grid.x) * 32,
                       static_cast<int>(threadgroup_position_in_grid.y) * 64);
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    op.run(mA, mB, cT);
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) cT[i] = 2.0f * cT[i] + 1.0f;
    cT.store(mC);
"""

MDT = {"half": mx.float16, "bfloat": mx.bfloat16, "float": mx.float32,
       "int8_t": mx.int8, "int32_t": mx.int32}

# (label, left, right, dest, relaxed)
COMBOS = [
    ("f16.f16.f16",   "half",   "half",         "half",    False),
    ("f16.f16.f32",   "half",   "half",         "float",   False),
    ("f16.f16.f16rx", "half",   "half",         "half",    True),
    ("bf16.bf16.bf16", "bfloat", "bfloat",      "bfloat",  False),
    ("f32.f32.f32",   "float",  "float",        "float",   False),
    ("f32.f32.f32rx", "float",  "float",        "float",   True),
    ("f16.i8.f16",    "half",   "int8_t",       "half",    False),
    ("i8.i8.i32",     "int8_t", "int8_t",       "int32_t", False),
    ("f16.i4.f16",    "half",   "int4b_format", "half",    False),
    ("bf16.i4.bf16",  "bfloat", "int4b_format", "bfloat",  False),
]

TILES = [(64, 32, 4), (64, 64, 4), (128, 64, 4), (128, 32, 4), (64, 32, 2)]

_cache = {}


def make_kernel(la, ra, da, TM, TN, SG, relaxed, M, N, K):
    key = (la, ra, da, TM, TN, SG, relaxed, M, N, K)
    if key not in _cache:
        name = f"na_{la[:2]}{ra[:2]}{da[:2]}_{TM}x{TN}x{SG}{int(relaxed)}"
        _cache[key] = mx.fast.metal_kernel(
            name=name.replace("_f", "f"), input_names=["A", "B"],
            output_names=["C"], header=HEADER,
            source=SOURCE.format(la=la, ra=ra, da=da, TM=TM, TN=TN, SG=SG,
                                 rstore="uchar" if ra == "int4b_format" else ra,
                                 relaxed=str(relaxed).lower(), M=M, N=N, K=K))
    return _cache[key]


def make_inputs(la, ra, M, N, K):
    """Small-int-valued inputs (exact in every format) + fp32 reference B."""
    mx.random.seed(7)
    a = mx.random.randint(-2, 3, (M, K))
    A = a.astype(MDT[la]) if la != "int8_t" else a.astype(mx.int8)
    if ra == "int4b_format":
        b = mx.random.randint(0, 4, (K, N))            # nibbles 0..3, sign-safe
        lo, hi = b[:, 0::2], b[:, 1::2]                # pack along N (extent0)
        B = (lo + 16 * hi).astype(mx.uint8)            # low nibble = even col
    else:
        b = mx.random.randint(-2, 3, (K, N))
        B = b.astype(MDT[ra]) if ra != "int8_t" else b.astype(mx.int8)
    mx.eval(A, B)
    return A, B, a.astype(mx.float32) @ b.astype(mx.float32)


def run_combo(label, la, ra, da, relaxed, TM, TN, SG, M, N, K, iters=30):
    kern = make_kernel(la, ra, da, TM, TN, SG, relaxed, M, N, K)
    A, B, ref = make_inputs(la, ra, M, N, K)
    out_dt = MDT[da]

    def fn():
        (C,) = kern(inputs=[A, B], grid=((N // TN) * SG * 32, M // TM, 1),
                    threadgroup=(SG * 32, 1, 1), output_shapes=[(M, N)],
                    output_dtypes=[out_dt], init_value=0)
        return C

    C = fn()
    err = mx.abs(C.astype(mx.float32) - ref).max().item()
    # values are small ints: half dest can overflow at large K sums, so
    # check with K-scaled tolerance; exact formats must be exact.
    tol = 0.0 if da == "int32_t" else (K * 0.01 if da != "float" else 1e-3)
    ok = err <= tol
    r = time_kernel(fn, iters=iters, warmup_seconds=1.5)
    tflops = 2 * M * N * K / r["median_s"] / 1e12
    return dict(label=label, tile=f"{TM}x{TN}x{SG}", ok=ok, err=err,
                tflops=tflops, iqr=r["iqr_rel"])


def coop_check(M=512):
    kern = mx.fast.metal_kernel(
        name="na_coop", input_names=["A", "B"], output_names=["C"],
        header=HEADER, source=COOP_SOURCE.format(M=M, N=M, K=M))
    mx.random.seed(0)
    A = (mx.random.normal((M, M)) * 0.1).astype(mx.float16)
    B = (mx.random.normal((M, M)) * 0.1).astype(mx.float16)
    mx.eval(A, B)
    (C,) = kern(inputs=[A, B], grid=(M // 32 * 128, M // 64, 1),
                threadgroup=(128, 1, 1), output_shapes=[(M, M)],
                output_dtypes=[mx.float32], init_value=0)
    ref = 2.0 * (A.astype(mx.float32) @ B.astype(mx.float32)) + 1.0
    err = mx.abs(C - ref).max().item()
    return dict(label="coop.epilogue", tile="64x32x4", ok=err < 1e-2,
                err=err, tflops=0.0, iqr=0.0)


def run(smoke=False):
    M = N = K = 1024 if smoke else 2048
    iters = 8 if smoke else 30
    rows = [coop_check()]

    # 1) tile sweep on the canonical NA combo
    best, best_t = None, 0.0
    for TM, TN, SG in (TILES[:2] if smoke else TILES):
        r = run_combo("f16.f16.f16", "half", "half", "half", False,
                      TM, TN, SG, M, N, K, iters)
        r["label"] = "tile." + r["tile"]
        rows.append(r)
        if r["ok"] and r["tflops"] > best_t:
            best, best_t = (TM, TN, SG), r["tflops"]

    # 2) format matrix at the best tile
    TM, TN, SG = best
    for label, la, ra, da, relaxed in COMBOS:
        rows.append(run_combo(label, la, ra, da, relaxed,
                              TM, TN, SG, M, N, K, iters))
    return rows


def main(smoke=False):
    print(f"{'probe':<16} {'tile':<10} {'ok':<4} {'TFLOPS':>8} {'iqr':>6}")
    for r in run(smoke):
        print(f"{r['label']:<16} {r['tile']:<10} {str(r['ok']):<4} "
              f"{r['tflops']:>8.2f} {r['iqr']:>6.3f}"
              + ("" if r["ok"] else f"  ERR={r['err']:.3f}"))


if __name__ == "__main__":
    import sys
    main(smoke="--smoke" in sys.argv)
