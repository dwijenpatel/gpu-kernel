"""Census: ALU ceilings — FMA throughput (independent chains) and
latency (dependent chain), FP32 and FP16.

FLOPs counted as 2 per fma. Throughput kernel: 8 independent
accumulator chains per thread expose ILP; latency kernel: 1 chain.

FP16 is measured BOTH scalar and packed. The original probe issued
scalar `half` FMAs and reported 4.3 TFLOPS, giving an fp32:fp16 ratio
of 1.26 where Apple's shader ALUs do fp16 at roughly twice fp32 when
operands are packed — so it measured the scalar issue rate, not the
ceiling. Per-core scaling from published A19 figures predicted ~6.4,
and the discrepancy was the probe, not the chip (2026-07-25).
`alu_fma_fp16_packed` is the honest fp16 shader ceiling; the scalar
number is kept because the gap between them is itself the finding.
"""

import mlx.core as mx

from harness.timing import time_kernel

_HDR = "#include <metal_stdlib>\nusing namespace metal;\n"
ITERS = 512
THREADS = 1 << 20
TG = 256

_SRC_THROUGHPUT = """
    uint i = thread_position_in_grid.x;
    T b = inp[(i + 1) % 1024];
    T c = inp[(i + 2) % 1024];
    T a0 = inp[i % 1024], a1 = a0 + T(1), a2 = a0 + T(2), a3 = a0 + T(3),
      a4 = a0 + T(4), a5 = a0 + T(5), a6 = a0 + T(6), a7 = a0 + T(7);
    for (uint k = 0; k < ITERS_N; k++) {
        a0 = fma(a0, b, c); a1 = fma(a1, b, c);
        a2 = fma(a2, b, c); a3 = fma(a3, b, c);
        a4 = fma(a4, b, c); a5 = fma(a5, b, c);
        a6 = fma(a6, b, c); a7 = fma(a7, b, c);
    }
    out[i % 1024] = float(a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7);
""".replace("ITERS_N", str(ITERS))

# half2: two lanes per instruction. Scalars are loaded individually and
# packed in-register so the input buffer stays a plain half array.
_SRC_THROUGHPUT_H2 = """
    uint i = thread_position_in_grid.x;
    half2 b = half2(inp[(i + 1) % 1024], inp[(i + 3) % 1024]);
    half2 c = half2(inp[(i + 2) % 1024], inp[(i + 4) % 1024]);
    half2 a0 = half2(inp[i % 1024], inp[(i + 5) % 1024]);
    half2 a1 = a0 + half2(1), a2 = a0 + half2(2), a3 = a0 + half2(3),
      a4 = a0 + half2(4), a5 = a0 + half2(5), a6 = a0 + half2(6),
      a7 = a0 + half2(7);
    for (uint k = 0; k < ITERS_N; k++) {
        a0 = fma(a0, b, c); a1 = fma(a1, b, c);
        a2 = fma(a2, b, c); a3 = fma(a3, b, c);
        a4 = fma(a4, b, c); a5 = fma(a5, b, c);
        a6 = fma(a6, b, c); a7 = fma(a7, b, c);
    }
    half2 s = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
    out[i % 1024] = float(s.x + s.y);
""".replace("ITERS_N", str(ITERS))

_SRC_LATENCY = """
    uint i = thread_position_in_grid.x;
    T b = inp[(i + 1) % 1024];
    T c = inp[(i + 2) % 1024];
    T a0 = inp[i % 1024];
    for (uint k = 0; k < ITERS_N; k++) a0 = fma(a0, b, c);
    out[i % 1024] = float(a0);
""".replace("ITERS_N", str(ITERS))


def _make_untyped(name, src):
    """No template parameter: the vector width is baked into the source."""
    k = mx.fast.metal_kernel(name=name, input_names=["inp"],
                             output_names=["out"], header=_HDR, source=src)

    def fn(x):
        (o,) = k(inputs=[x], grid=(THREADS, 1, 1), threadgroup=(TG, 1, 1),
                 output_shapes=[(1024,)], output_dtypes=[mx.float32])
        return o
    return fn


def _make(name, src, dtype):
    k = mx.fast.metal_kernel(name=name, input_names=["inp"],
                             output_names=["out"], header=_HDR, source=src)
    def fn(x):
        (o,) = k(inputs=[x], template=[("T", dtype)],
                 grid=(THREADS, 1, 1), threadgroup=(TG, 1, 1),
                 output_shapes=[(1024,)], output_dtypes=[mx.float32])
        return o
    return fn


def run(iters: int = 15, warmup_seconds: float = 1.5) -> list[dict]:
    x32 = mx.random.uniform(0.9, 1.1, (1024,)).astype(mx.float32)
    x16 = x32.astype(mx.float16)
    mx.eval(x32, x16)
    cases = [
        # name, kernel, input, chains, lanes-per-op
        ("alu_fma_fp32", _make("fma32t", _SRC_THROUGHPUT, mx.float32), x32, 8, 1),
        ("alu_fma_fp16_scalar", _make("fma16t", _SRC_THROUGHPUT, mx.float16), x16, 8, 1),
        ("alu_fma_fp16_packed", _make_untyped("fma16x2t", _SRC_THROUGHPUT_H2), x16, 8, 2),
        ("alu_lat_fp32", _make("fma32l", _SRC_LATENCY, mx.float32), x32, 1, 1),
        ("alu_lat_fp16", _make("fma16l", _SRC_LATENCY, mx.float16), x16, 1, 1),
    ]
    out = []
    for name, fn, x, chains, lanes in cases:
        r = time_kernel(fn, x, iters=iters, warmup=5,
                        warmup_seconds=warmup_seconds)
        flops = THREADS * ITERS * chains * 2 * lanes
        out.append({"probe": name, "tflops": flops / r["median_s"] / 1e12,
                    "median_ms": r["median_s"] * 1e3, "iqr_rel": r["iqr_rel"]})
    return out


def main(smoke: bool = False) -> None:
    print(f"{'probe':<22} {'TFLOPS':>8} {'iqr%':>5}")
    for r in run(iters=5 if smoke else 15,
                 warmup_seconds=0.3 if smoke else 1.5):
        print(f"{r['probe']:<22} {r['tflops']:>8.2f} {r['iqr_rel']*100:>4.1f}")


if __name__ == "__main__":
    import sys
    main(smoke="--smoke" in sys.argv)
