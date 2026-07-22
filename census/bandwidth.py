"""Census: achieved bandwidth by access pattern and working-set size.

Probes: read-only, write-only, copy, random-gather. Sizes sweep the
cache hierarchy (SLC cliffs show as bandwidth steps). Traffic counted
explicitly per probe; GB/s = bytes / median_s / 1e9.
"""

import mlx.core as mx

from harness.timing import time_kernel

_HDR = "#include <metal_stdlib>\nusing namespace metal;\n"

_read_k = mx.fast.metal_kernel(
    name="bw_read", input_names=["inp", "nbuf"], output_names=["out"],
    header=_HDR, source="""
    uint i = thread_position_in_grid.x;
    uint stride = threads_per_grid.x;
    uint n = nbuf[0];
    float acc = 0.0f;
    for (uint j = i; j < n; j += stride) acc += inp[j];
    out[i % 1024] = acc;
""")

_write_k = mx.fast.metal_kernel(
    name="bw_write", input_names=["nbuf"], output_names=["out"],
    header=_HDR, source="""
    uint i = thread_position_in_grid.x;
    uint stride = threads_per_grid.x;
    uint n = nbuf[0];
    for (uint j = i; j < n; j += stride) out[j] = 1.0f;
""")

_copy_k = mx.fast.metal_kernel(
    name="bw_copy", input_names=["inp", "nbuf"], output_names=["out"],
    header=_HDR, source="""
    uint i = thread_position_in_grid.x;
    uint stride = threads_per_grid.x;
    uint n = nbuf[0];
    for (uint j = i; j < n; j += stride) out[j] = inp[j];
""")

_gather_k = mx.fast.metal_kernel(
    name="bw_gather", input_names=["inp", "idx", "nbuf"], output_names=["out"],
    header=_HDR, source="""
    uint i = thread_position_in_grid.x;
    uint stride = threads_per_grid.x;
    uint n = nbuf[0];
    for (uint j = i; j < n; j += stride) out[j] = inp[idx[j]];
""")

THREADS = 1 << 18
TG = 256


def _launch(kernel, inputs, out_shape):
    def fn(*args):
        (o,) = kernel(inputs=list(args), grid=(THREADS, 1, 1),
                      threadgroup=(TG, 1, 1),
                      output_shapes=[out_shape], output_dtypes=[mx.float32])
        return o
    return fn


def run(size_mb: int, iters: int = 20, warmup_seconds: float = 1.5) -> list[dict]:
    """Returns one dict per probe: {probe, size_mb, gbs, median_ms, iqr_rel}."""
    n = size_mb * 1024 * 1024 // 4
    nbuf = mx.array([n], dtype=mx.uint32)
    x = mx.random.normal((n,)).astype(mx.float32)
    idx = mx.random.randint(0, n, (n,), dtype=mx.uint32)
    mx.eval(x, idx)

    probes = [
        ("read",   _launch(_read_k, None, (1024,)), (x, nbuf), n * 4),
        ("write",  _launch(_write_k, None, (n,)),   (nbuf,),   n * 4),
        ("copy",   _launch(_copy_k, None, (n,)),    (x, nbuf), n * 8),
        ("gather", _launch(_gather_k, None, (n,)),  (x, idx, nbuf), n * 12),
    ]
    results = []
    for name, fn, args, nbytes in probes:
        r = time_kernel(fn, *args, iters=iters, warmup=5,
                        warmup_seconds=warmup_seconds)
        results.append({
            "probe": f"bw_{name}", "size_mb": size_mb,
            "gbs": nbytes / r["median_s"] / 1e9,
            "median_ms": r["median_s"] * 1e3, "iqr_rel": r["iqr_rel"],
        })
    del x, idx
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    return results


def main(smoke: bool = False) -> None:
    sizes = [4, 16, 64] if smoke else [4, 16, 64, 256, 1024, 2048, 3072]
    iters = 8 if smoke else 20
    print(f"{'probe':<10} {'size':>6} {'GB/s':>8} {'iqr%':>5}")
    for s in sizes:
        for r in run(s, iters=iters, warmup_seconds=0.3 if smoke else 1.5):
            print(f"{r['probe']:<10} {r['size_mb']:>5}M {r['gbs']:>8.1f} "
                  f"{r['iqr_rel']*100:>4.1f}")


if __name__ == "__main__":
    import sys
    main(smoke="--smoke" in sys.argv)
