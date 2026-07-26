"""Control experiment: is the hd=256 prefill deficit the kernel or the mask?

MLX runs prefill attention at 34% of the fp16 ceiling at hd=256 and at
78 to 113% at hd=128 and hd=64. That gap is the largest the project has
found and the whole case for campaign #3 rests on it. But "prefill
attention" is two things at once, and they need different fixes:

  the attention kernel      -> a search problem, weeks
  the causal-mask path      -> probably a dispatch or masking bug, days

Nothing measured so far separates them, because every prefill probe has
used mask="causal". So this runs the same shapes both ways.

Reading the result:

  both mask modes slow at hd=256   the kernel. Campaign #3 is real.
  only causal slow at hd=256       the mask path. Targeted fix, no search.
  neither slow                     our own probe is wrong. Back to
                                   instrumentation before anything else.

FLOP accounting matters here. With q of length M aligned to the end of a
length-L key sequence, causal masking removes only the upper triangle of
the last M columns, so it does (L - M/2)/L of the work: 97% at M=2048,
L=32768. The two modes are therefore near-identical in arithmetic and the
comparison is clean, but each is scored against its own FLOP count rather
than assumed equal.

    uv run python -m audit.mask_control
"""

import argparse
import csv
import os
import time

import mlx.core as mx

from audit.chain_audit import _time_strips, MIX
from audit.shapes import PEAK_T16
from harness.gpulock import gpu_lock

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "telemetry", "mask_control.csv")

# (label, H, KVH) — qwen35b's real attention shape, plus the sweep shape that
# produced the decode numbers, so the two are comparable.
SHAPES = [("qwen35b H16/KVH2", 16, 2), ("sweep H32/KVH4", 32, 4)]


def probe(H, KVH, hd, M, L, mask, strip, rounds, warmup_s):
    """Chained prefill attention. Returns (TFLOPS, sigma, flops_per_call)."""
    qs = [mx.random.normal((1, H, M, hd)).astype(mx.float16) for _ in range(2)]
    k = mx.random.normal((1, KVH, L, hd)).astype(mx.float16)
    v = mx.random.normal((1, KVH, L, hd)).astype(mx.float16)
    mx.eval(qs, k, v)
    scale = hd ** -0.5
    n = max(1, strip // 16)

    def strip_fn():
        q = qs[0]
        for i in range(n):
            o = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale,
                                                     mask=mask)
            q = qs[(i + 1) % 2] + o * MIX
        mx.eval(q)

    # Untimed pass first: the first call at a new shape compiles kernels and
    # reads up to 17% slow (METHODOLOGY section 2).
    strip_fn()
    mx.synchronize()
    med, sig = _time_strips(strip_fn, rounds, warmup_s)
    per = med / n
    # causal removes the upper triangle of the trailing M columns
    frac = 1.0 if mask is None else (L - M / 2) / L
    flops = 2 * 2 * H * M * L * hd * frac
    del qs, k, v
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    return flops / per / 1e12, sig, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hd", type=int, nargs="+", default=[64, 128, 256])
    ap.add_argument("--M", type=int, default=2048)
    ap.add_argument("--L", type=int, default=32768)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    strip = 16 if args.smoke else 32
    rounds = 3 if args.smoke else 8
    ws = 0.2 if args.smoke else 0.6

    rows = []
    with gpu_lock(tag="mask_control"):
        print(f"prefill attention, M={args.M} L={args.L}, ceiling "
              f"{PEAK_T16} TFLOPS fp16\n")
        for label, H, KVH in SHAPES:
            print(f"{label}")
            print(f"{'hd':>6} {'mask=None':>22} {'mask=causal':>22} {'ratio':>7}")
            print("-" * 60)
            for hd in args.hd:
                out = {}
                for mask in (None, "causal"):
                    tf, sig, per = probe(H, KVH, hd, args.M, args.L, mask,
                                         strip, rounds, ws)
                    out[str(mask)] = (tf, sig, per)
                    rows.append(dict(shape=label, H=H, KVH=KVH, hd=hd,
                                     M=args.M, L=args.L,
                                     mask=("none" if mask is None else "causal"),
                                     tflops=round(tf, 3),
                                     pct_ceiling=round(100 * tf / PEAK_T16, 1),
                                     ms=round(per * 1e3, 3),
                                     sigma=round(sig, 5)))
                n_tf, n_s, _ = out["None"]
                c_tf, c_s, _ = out["causal"]
                print(f"{hd:>6} {n_tf:>9.2f} TF {100*n_tf/PEAK_T16:>5.0f}% "
                      f"{c_tf:>10.2f} TF {100*c_tf/PEAK_T16:>5.0f}% "
                      f"{c_tf/n_tf:>7.2f}")
            print()

    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["ts"] + list(rows[0].keys()))
        if new:
            w.writeheader()
        for r in rows:
            w.writerow(dict(ts=time.strftime("%Y-%m-%dT%H:%M:%S"), **r))
    print(f"wrote {len(rows)} rows -> {OUT}")


if __name__ == "__main__":
    main()
