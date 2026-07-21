"""First micro-measurement: achieved copy bandwidth vs working-set size.

Bytes counted as read+write (copy moves 2x the buffer). Run:
    uv run python -m harness.bandwidth_probe
Keep sizes modest if a model server is resident (shared 24GB).
"""

import mlx.core as mx

from harness.timing import time_kernel

COPY_SRC = "uint i = thread_position_in_grid.x; out[i] = inp[i];"

copy_kernel = mx.fast.metal_kernel(
    name="copy1d",
    input_names=["inp"],
    output_names=["out"],
    source=COPY_SRC,
)


def run_copy(x: mx.array) -> mx.array:
    (out,) = copy_kernel(
        inputs=[x],
        grid=(x.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )
    return out


def main() -> None:
    print(f"{'size':>10}  {'median_ms':>10}  {'GB/s':>7}  {'iqr%':>5}")
    for mb in (4, 16, 64, 256, 512):
        n = mb * 1024 * 1024 // 4
        x = mx.random.normal((n,)).astype(mx.float32)
        mx.eval(x)
        r = time_kernel(run_copy, x, iters=30, warmup=8)
        gbs = 2 * n * 4 / r["median_s"] / 1e9
        print(f"{mb:>8}MB  {r['median_s']*1e3:>10.3f}  {gbs:>7.1f}  {r['iqr_rel']*100:>4.1f}")


if __name__ == "__main__":
    main()
