"""Census polish: sustained-load throttle curve.

Runs the 256MB copy kernel continuously for `minutes`, recording the
median GB/s of consecutive 30s windows. Shows whether/when the 14"
chassis throttles under steady GPU load (the overnight-search regime).
"""

import time

import mlx.core as mx

from census.bandwidth import _copy_k, THREADS, TG


def run(minutes=20.0, window_s=30.0):
    n = 256 * 1024 * 1024 // 4
    x = mx.random.normal((n,)).astype(mx.float32)
    nbuf = mx.array([n], dtype=mx.uint32)
    mx.eval(x)

    def once():
        (o,) = _copy_k(inputs=[x, nbuf], grid=(THREADS, 1, 1),
                       threadgroup=(TG, 1, 1), output_shapes=[(n,)],
                       output_dtypes=[mx.float32])
        mx.eval(o)

    rows = []
    t_end = time.perf_counter() + minutes * 60
    while time.perf_counter() < t_end:
        w_end = time.perf_counter() + window_s
        samples = []
        while time.perf_counter() < w_end:
            t0 = time.perf_counter()
            once()
            samples.append(time.perf_counter() - t0)
        samples.sort()
        med = samples[len(samples) // 2]
        rows.append(dict(t_min=round((time.perf_counter() - (t_end - minutes * 60)) / 60, 2),
                         gbs=2 * n * 4 / med / 1e9, n=len(samples)))
    return rows


def main(smoke=False):
    for r in run(minutes=1.0 if smoke else 20.0,
                 window_s=10.0 if smoke else 30.0):
        print(f"t={r['t_min']:>6.2f}min  {r['gbs']:>7.1f} GB/s  (n={r['n']})")


if __name__ == "__main__":
    import sys
    main(smoke="--smoke" in sys.argv)
