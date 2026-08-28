"""Why does string-causal hd256 prefill 'fall' from ~89% (kL 4k) to
~66% (kL 32k)? Hypothesis under test: the fall is an artifact of the
full-rectangle FLOP denominator. The causal kernel skips key blocks
past the diagonal; at kL=4096/M=2048 that is ~25% of the rectangle, at
32k ~3%. pct_corr divides by VISIBLE work only. If pct_corr is flat
across kL, the cliff is accounting, not the kernel. hd128 runs as a
control (same accounting applies; its absolute level shows the dsplit
gap). M fixed at 2048."""
import os, sys, csv, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mlx.core as mx
from audit.op_sweep import MIX, PEAK_T16, _time_strips, dispatch_floor
from harness.gpulock import gpu_lock

H, KVH, M = 16, 8, 2048
OUT = "telemetry/sdpa_string_probe.csv"

def cell(HD, kL, strip, rounds, ws):
    qs = [mx.random.normal((1, H, M, HD)).astype(mx.float16) for _ in range(2)]
    k = mx.random.normal((1, KVH, kL, HD)).astype(mx.float16)
    v = mx.random.normal((1, KVH, kL, HD)).astype(mx.float16)
    mx.eval(qs, k, v)
    n = max(1, strip // 8)
    def strip_fn():
        q = qs[0]
        for i in range(n):
            o = mx.fast.scaled_dot_product_attention(q, k, v, scale=HD**-0.5,
                                                     mask="causal")
            q = qs[(i + 1) % 2] + o * MIX
        mx.eval(q)
    med, sig = _time_strips(strip_fn, rounds, ws)
    per = med / n
    full = 2 * 2 * H * M * kL * HD
    vis_frac = (kL - (M - 1) / 2) / kL      # causal-visible share of rectangle
    raw = 100 * (full / (PEAK_T16 * 1e12)) / per
    corr = 100 * (full * vis_frac / (PEAK_T16 * 1e12)) / per
    row = dict(probe=f"str_hd{HD}_L{kL}", us=per*1e6, sigma=sig,
               pct_raw=round(raw, 1), pct_corr=round(corr, 1),
               vis=round(vis_frac, 3))
    print(f"hd{HD} L={kL:6d}  {per*1e6:9.0f} us  raw {raw:5.1f}%  "
          f"corrected {corr:5.1f}%  (visible {vis_frac:.3f})  sig {100*sig:.2f}%")
    del qs, k, v
    if hasattr(mx, "clear_cache"): mx.clear_cache()
    return row

with gpu_lock("sdpa_string_probe"):
    strip, rounds, ws = 32, 12, 0.7
    rows = []
    for HD in (256, 128):
        for kL in (4096, 8192, 16384, 32768):
            rows.append(cell(HD, kL, strip, rounds, ws))
    rows.append(cell(256, 4096, strip, rounds, ws))  # drift control
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["ts"] + list(rows[0]))
        if new: w.writeheader()
        for r in rows: w.writerow(dict(ts=time.strftime("%Y-%m-%dT%H:%M:%S"), **r))
    print("appended ->", OUT)
