"""Census: matmul ceilings.

Two measurements per size:
- mx.matmul TFLOPS per dtype — MLX's best path. On M5, MLX routes
  matmul through the Neural Accelerators, so the fp16/bf16 curves are
  our first NA datapoints (upper envelope available without metal-cpp).
- a hand-rolled simdgroup_matrix fp16 GEMM — the classic simdgroup
  path, i.e. what the NA curve should be compared AGAINST.

The gap (mx.matmul fp16) / (simdgroup GEMM) bounds what NA adds.
Checksum-gated: results verified against mx.matmul within tolerance.
"""

import mlx.core as mx
import numpy as np

from harness.timing import time_kernel

_HDR = ("#include <metal_stdlib>\n"
        "#include <metal_simdgroup_matrix>\n"
        "using namespace metal;\n")

# 16x16 block tile per threadgroup; 4 simdgroups in a 2x2 arrangement,
# each owning one 8x8 output fragment. Modest by design: this probes
# the simdgroup_matrix instruction path, not peak-GEMM engineering.
_sg_gemm = mx.fast.metal_kernel(
    name="sg_gemm16", input_names=["a", "b", "nbuf"], output_names=["out"],
    header=_HDR, source="""
    uint n = nbuf[0];
    uint tiles_x = n / 16;
    uint tile = threadgroup_position_in_grid.x;
    uint tx = tile % tiles_x, ty = tile / tiles_x;
    uint sg = simdgroup_index_in_threadgroup;
    uint sr = sg / 2, sc = sg % 2;
    uint row0 = ty * 16 + sr * 8, col0 = tx * 16 + sc * 8;
    simdgroup_half8x8 A, B;
    simdgroup_half8x8 acc = simdgroup_half8x8(0.0h);
    for (uint k = 0; k < n; k += 8) {
        simdgroup_load(A, a + row0 * n + k, n);
        simdgroup_load(B, b + k * n + col0, n);
        simdgroup_multiply_accumulate(acc, A, B, acc);
    }
    simdgroup_store(acc, out + row0 * n + col0, n);
""")


def _sg_fn(a, b, nbuf, n):
    tiles = (n // 16) * (n // 16)
    (o,) = _sg_gemm(inputs=[a, b, nbuf], grid=(tiles * 128, 1, 1),
                    threadgroup=(128, 1, 1),
                    output_shapes=[(n, n)], output_dtypes=[mx.float16])
    return o


def run(sizes, iters: int = 12, warmup_seconds: float = 1.5) -> list[dict]:
    out = []
    for n in sizes:
        flops = 2.0 * n * n * n
        nbuf = mx.array([n], dtype=mx.uint32)
        for dtype, tag in ((mx.float32, "fp32"), (mx.float16, "fp16"),
                           (mx.bfloat16, "bf16")):
            a = (mx.random.normal((n, n)) * 0.1).astype(dtype)
            b = (mx.random.normal((n, n)) * 0.1).astype(dtype)
            mx.eval(a, b)
            r = time_kernel(mx.matmul, a, b, iters=iters, warmup=5,
                            warmup_seconds=warmup_seconds)
            out.append({"probe": f"mxmm_{tag}", "n": n,
                        "tflops": flops / r["median_s"] / 1e12,
                        "iqr_rel": r["iqr_rel"]})
            if dtype == mx.float16:
                got = _sg_fn(a, b, nbuf, n)
                want = mx.matmul(a, b)
                mx.eval(got, want)
                g, w = np.array(got, dtype=np.float32), np.array(want, dtype=np.float32)
                rel = float(np.max(np.abs(g - w)) / (np.max(np.abs(w)) + 1e-9))
                if rel > 0.1:
                    out.append({"probe": "sgmm_fp16", "n": n, "tflops": 0.0,
                                "iqr_rel": 0.0, "error": f"CHECKSUM FAIL rel={rel:.3f}"})
                else:
                    r2 = time_kernel(_sg_fn, a, b, nbuf, n, iters=iters,
                                     warmup=5, warmup_seconds=warmup_seconds)
                    out.append({"probe": "sgmm_fp16", "n": n,
                                "tflops": flops / r2["median_s"] / 1e12,
                                "iqr_rel": r2["iqr_rel"]})
            del a, b
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
    return out


def main(smoke: bool = False) -> None:
    from harness.nax_check import require_nax
    require_nax()
    sizes = [512, 1024] if smoke else [1024, 2048, 3072, 4096]
    print(f"{'probe':<11} {'n':>5} {'TFLOPS':>8} {'iqr%':>5}")
    for r in run(sizes, iters=5 if smoke else 12,
                 warmup_seconds=0.3 if smoke else 1.5):
        note = r.get("error", "")
        print(f"{r['probe']:<11} {r['n']:>5} {r['tflops']:>8.2f} "
              f"{r['iqr_rel']*100:>4.1f} {note}")


if __name__ == "__main__":
    import sys
    main(smoke="--smoke" in sys.argv)
