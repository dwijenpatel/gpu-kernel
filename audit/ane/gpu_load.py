# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx"]
# ///
"""GPU arm for the interference test. usage: gpu_load.py stream|compute SECS [START_EPOCH] [TAIL_S]
stream : dependent chain of fp16 matvecs over 8 rotated 8192x8192 matrices (1.07 GB) -> GB/s
compute: dependent chain of 4096^2 fp16 matmuls -> TFLOP/s
Prints one JSON line: per-iteration median and quartiles over the timed window."""
import sys, time, json, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "harness"))
import mlx.core as mx
from gpulock import gpu_lock
kind, secs = sys.argv[1], float(sys.argv[2]); at = float(sys.argv[3]) if len(sys.argv) > 3 else time.time() + 1.5; tail = float(sys.argv[4]) if len(sys.argv) > 4 else 0
with gpu_lock(f"ane_probe-{kind}", check_nax=False):
    mx.random.seed(0)
    if kind == "stream":
        n, k = 8192, 8
        W = [(mx.random.normal((n, n)) / n**0.5).astype(mx.float16) for _ in range(k)]; x0 = mx.random.normal((n, 1)).astype(mx.float16)
        mx.eval(W, x0); amt, unit = 2 * n * n * k / 1e9, "GB/s"
        def step(x):
            for w in W: x = w @ x
            return x
    else:
        n, k = 4096, 4
        W = [(mx.random.normal((n, n)) / n**0.5).astype(mx.float16)]; x0 = mx.random.normal((n, n)).astype(mx.float16)
        mx.eval(W, x0); amt, unit = 2 * n**3 * k / 1e12, "TFLOP/s"
        def step(x):
            for _ in range(k): x = W[0] @ x
            return x
    ready = time.time()
    while time.time() < at: mx.eval(step(x0))
    lat = []; t0 = time.perf_counter(); ts = time.time()
    while time.perf_counter() - t0 < secs:
        s = time.perf_counter(); mx.eval(step(x0)); lat.append(time.perf_counter() - s)
    t = time.perf_counter()
    while time.perf_counter() - t < tail: mx.eval(step(x0))
lat.sort(); q = lambda p: lat[int(p * (len(lat) - 1))]
print(json.dumps(dict(kind=kind, unit=unit, rate=amt / q(.5), rate_q=[amt / q(.75), amt / q(.25)], n=len(lat), ms=q(.5) * 1e3, t_start=ts, warm_s=at - ready)))
