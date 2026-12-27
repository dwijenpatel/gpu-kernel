"""Audit v3: full decode+prefill op sweep, against a measured dispatch floor.

Audits v1 and v2 covered four ops (moe_ffn, attn_proj, sdpa, prefill
qmm) and found exactly one pothole. But a decode step dispatches ~26
kernels per layer, so v2 scored maybe a sixth of the graph and the rest
was invisible. Two things fall out of that blind spot:

1. A ~4 ms/token residual over the bandwidth roofline that is
   context-INDEPENDENT (4.81 ms at ctx=512, 3.96 ms at 32k), i.e. fixed
   per-token cost, not bandwidth. At ~1250 dispatches/token that is
   ~3.2 us each — consistent with launch overhead, but never measured.
2. sdpa's efficiency varies from 48.7% to ~92% across head dims with no
   model of WHY, because only hd=256 and hd=64 were ever audited.

So v3 adds three things v2 could not express:

  DISPATCH FLOOR. Measure per-kernel launch cost directly. Then every
  op reports `launch_frac` = floor / measured. An op at 20% of roofline
  with launch_frac 0.95 is not a slow kernel — it is a kernel that
  should not exist as a separate dispatch. That distinction decides
  whether the fix is a better kernel or a fused one, and v2 could not
  tell them apart.

  CONTROLLED hd SWEEP. Hold H/KVH/L fixed, vary head_dim alone. Real
  model shapes confound hd with head count and KV-head count; this
  isolates the variable that actually predicts MLX's sdpa weakness.

  PREFILL ATTENTION. Never audited at any point. At 32k it is ~70% of
  prefill FLOPs (422 TF vs 178 TF of GEMM) and it is the TTFT path,
  which is what agentic coding is bottlenecked on.

Method is inherited from v2 and is not optional: dependent-chain strips
(single-call timing conflated dispatch latency with kernel efficiency
and inflated headroom by 20-65 points), rotating buffers so the SLC
cannot serve what real serving would miss, and sigma reported per probe.

Ceilings come from the device profile, never hardcoded.

    uv run python -m audit.op_sweep --smoke
    uv run python -m audit.op_sweep            # full, writes telemetry/audit3.csv
"""

import argparse
import csv
import os
import statistics
import time

import mlx.core as mx
import numpy as np

from audit.chain_audit import _q, _time_strips, GROUP, BITS, MIX
from audit.shapes import MODELS, PEAK_BW, PEAK_T16
from harness.gpulock import gpu_lock

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "telemetry", "audit3.csv")


# --------------------------------------------------------------- dispatch floor

def dispatch_floor(strip, rounds, warmup_s):
    """Per-kernel launch cost, measured two ways.

    `graph`: a chain of trivial elementwise ops on a 1-element array.
    No mx.compile, so MLX emits one kernel per op; this is the cost the
    real decode graph actually pays per node.

    `kernel`: a hand-written 1-thread Metal kernel, chained. Isolates
    raw command-encoding cost from MLX's graph machinery. The gap
    between them is MLX overhead rather than Metal overhead.
    """
    x0 = mx.array([1.0], dtype=mx.float32)
    mx.eval(x0)

    def graph_strip():
        x = x0
        for _ in range(strip):
            x = x + 1.0
        mx.eval(x)

    med, sig = _time_strips(graph_strip, rounds, warmup_s)
    graph_us = med / strip * 1e6

    src = "uint i=thread_position_in_grid.x; if(i==0){ out[0]=inp[0]+1.0f; }"
    k = mx.fast.metal_kernel(name="dispatch_probe", input_names=["inp"],
                             output_names=["out"], source=src,
                             ensure_row_contiguous=True)

    def kern_strip():
        x = x0
        for _ in range(strip):
            x = k(inputs=[x], output_shapes=[(1,)],
                  output_dtypes=[mx.float32], grid=(1, 1, 1),
                  threadgroup=(1, 1, 1))[0]
        mx.eval(x)

    med2, sig2 = _time_strips(kern_strip, rounds, warmup_s)

    # PIPELINED floor: `strip` INDEPENDENT ops in one graph. The chained
    # numbers above are serialized round-trip latency — an upper bound that
    # only applies to ops on the critical path. Real decode overlaps
    # independent work (q/k/v projections do not wait on each other), which
    # is why chained cost x dispatch count overshoots the measured 4.02 ms
    # fixed overhead by ~3x. The chained/pipelined RATIO is the honest
    # estimate of how much a fusion pass could actually recover.
    xs = [mx.array([float(i)], dtype=mx.float32) for i in range(strip)]
    mx.eval(xs)

    def pipe_strip():
        mx.eval([x + 1.0 for x in xs])

    med3, sig3 = _time_strips(pipe_strip, rounds, warmup_s)
    return dict(graph_us=graph_us, kernel_us=med2 / strip * 1e6,
                pipe_us=med3 / strip * 1e6, sigma=max(sig, sig2, sig3))


# ------------------------------------------------------------------ small ops

def _chain(fn, x0, strip, rounds, warmup_s):
    """Per-step seconds for a self-chaining op: fn(x) -> x, same shape."""
    def strip_fn():
        x = x0
        for _ in range(strip):
            x = fn(x)
        mx.eval(x)
    med, sig = _time_strips(strip_fn, rounds, warmup_s)
    return med / strip, sig


def small_ops(m, strip, rounds, warmup_s, floor_us):
    """Ops the previous audits never scored.

    Two measurement traps, both hit on the first run of this module:

    SCAFFOLDING. Chaining an op as `f(x)*MIX + x` costs three dispatches,
    not one, so the glue dominates a launch-bound op and every derived
    number is wrong. Ops that return their own shape are therefore
    SELF-chained with zero glue; the rest get a paired scaffold-only
    measurement on identical shapes which is subtracted.

    n_ops. Some ops are irreducibly several dispatches (swiglu is
    sigmoid+mul+mul). `us_per_dispatch = net_us / n_ops` is what
    compares against the floor; `us` alone would understate them.
    """
    d, H, KVH, HD = m["d"], m["heads"], m["kv_heads"], m["hd"]
    E, ff, vocab = m["experts"], m["ff"], m.get("vocab", 151936)
    rows = []

    def probe(name, fn, x0, nbytes, n_ops=1, scaffold=None):
        mx.eval(x0)
        t, sig = _chain(fn, x0, strip, rounds, warmup_s)
        if scaffold is not None:
            ts, _ = _chain(scaffold, x0, strip, rounds, warmup_s)
            t = max(t - ts, 1e-9)
        us = t * 1e6
        ideal_s = nbytes / (PEAK_BW * 1e9)
        rows.append(dict(probe=name, us=us, sigma=sig, n_ops=n_ops,
                         gbs=nbytes / t / 1e9,
                         pct_roof=100 * ideal_s / t,
                         launch_frac=floor_us / (us / n_ops)))

    hid = mx.random.normal((1, 1, d)).astype(mx.float16)
    w = mx.random.normal((d,)).astype(mx.float16)
    probe("rms_norm_d", lambda x: mx.fast.rms_norm(x, w, 1e-6), hid, 2 * d * 2)

    qh = mx.random.normal((1, H, 1, HD)).astype(mx.float16)
    probe("rope", lambda x: mx.fast.rope(x, HD, traditional=False, base=1e6,
                                         scale=1.0, offset=0),
          qh, 2 * H * HD * 2)

    g = mx.random.normal((1, 1, E)).astype(mx.float16)
    probe("softmax_experts", lambda x: mx.softmax(x, axis=-1, precise=True),
          g, 2 * E * 2)

    c = mx.random.normal((1, 1, d)).astype(mx.float16) * MIX
    mx.eval(c)
    probe("residual_add", lambda x: x + c, hid, 3 * d * 2)

    h = mx.random.normal((1, 1, ff)).astype(mx.float16)
    probe("swiglu", lambda x: x * mx.sigmoid(x) * h, h, 3 * ff * 2, n_ops=3)

    # Router top-k. Self-chained via take_along_axis, which returns the
    # input shape — this is also literally the mlx-lm router pattern
    # (qwen3_moe.py:131-132). Scaffold subtraction was tried first and is
    # useless here: op and glue are both launch-dominated and within noise
    # of each other, so the difference came out NEGATIVE.
    k_top = m["used"]
    probe("router_topk",
          lambda x: mx.take_along_axis(
              x, mx.argpartition(x, kth=-k_top, axis=-1), axis=-1),
          g, 2 * E * 2, n_ops=2)

    lw = _q((vocab, d))                # the one BIG per-token GEMV
    probe("lm_head_gemv",
          lambda x: mx.quantized_matmul(x, *lw, transpose=True,
                                        group_size=GROUP, bits=BITS)[..., :d],
          mx.random.normal((1, d)).astype(mx.float16),
          int(vocab * d * (BITS / 8 + 2 / GROUP * 2)))

    logits = mx.random.normal((1, vocab)).astype(mx.float16)
    probe("sample_argmax",
          lambda x: x + mx.argmax(x, axis=-1).astype(x.dtype) * MIX,
          logits, vocab * 2, n_ops=1, scaffold=lambda x: x + x[0, 0] * MIX)
    return rows


def kv_cache_update(m, kv_len, strip, rounds, warmup_s, floor_us):
    """Drive mlx-lm's REAL KVCache, not a stand-in.

    First version of this probe used mx.concatenate and scored 92% of
    bandwidth — describing an operation mlx-lm never performs. The real
    class (models/cache.py:325) preallocates in 256-token steps and
    slice-assigns, so the per-token path is O(1) with a concat only
    every 256 tokens. Measuring the stand-in would have reported a
    healthy op and hidden whatever the real one costs.
    """
    from mlx_lm.models.cache import KVCache
    KVH, HD = m["kv_heads"], m["hd"]
    cache = KVCache()
    warm = mx.random.normal((1, KVH, kv_len, HD)).astype(mx.float16)
    cache.update_and_fetch(warm, warm)      # fill to kv_len
    new = mx.random.normal((1, KVH, 1, HD)).astype(mx.float16)
    for _ in range(strip):                  # force capacity ONCE, up front
        cache.update_and_fetch(new, new)
    mx.eval(new, cache.keys, cache.values)

    # Rewind the write cursor each strip instead of letting the cache grow.
    # Without this the cache advances through every warmup and timing round —
    # thousands of tokens at full settings — so the probe both drifts and
    # allocates without bound. Steady-state (no growth) is the right thing to
    # measure: the 256-token growth concat is a separate, 1-in-256 cost.
    def strip_fn():
        cache.offset = kv_len
        for _ in range(strip):
            k, v = cache.update_and_fetch(new, new)
        mx.eval(k[..., -1:, :], v[..., -1:, :])

    med, sig = _time_strips(strip_fn, rounds, warmup_s)
    per = med / strip
    nbytes = 2 * KVH * HD * 2               # one token in: what SHOULD move
    return dict(probe=f"kv_update_{kv_len}", us=per * 1e6, sigma=sig, n_ops=1,
                gbs=nbytes / per / 1e9,
                pct_roof=100 * (nbytes / (PEAK_BW * 1e9)) / per,
                launch_frac=floor_us / (per * 1e6))


# ------------------------------------------------------------------- attention

def sdpa_hd_sweep(H, KVH, kv_len, hds, strip, rounds, warmup_s, floor_us):
    """Isolate head_dim. Real models confound hd with H and KVH; this
    holds both fixed so the resulting curve is attributable to hd alone.
    This is the experiment that turns 'MLX sdpa is 49-92% depending on
    shape' into a model of which shapes to target."""
    out = []
    for HD in hds:
        kv_bytes = 2 * KVH * kv_len * HD * 2
        R = max(2, int(48e6 // kv_bytes) + 1)
        ks = [mx.random.normal((1, KVH, kv_len, HD)).astype(mx.float16) for _ in range(R)]
        vs = [mx.random.normal((1, KVH, kv_len, HD)).astype(mx.float16) for _ in range(R)]
        qs = [mx.random.normal((1, H, 1, HD)).astype(mx.float16) for _ in range(strip)]
        mx.eval(ks, vs, qs)
        scale = HD ** -0.5

        def strip_fn():
            q = qs[0]
            for i in range(strip):
                o = mx.fast.scaled_dot_product_attention(
                    q, ks[i % R], vs[i % R], scale=scale)
                q = qs[(i + 1) % strip] + o * MIX
            mx.eval(q)

        med, sig = _time_strips(strip_fn, rounds, warmup_s)
        per = med / strip
        out.append(dict(probe=f"sdpa_hd{HD}_L{kv_len}", us=per * 1e6, sigma=sig,
                        gbs=kv_bytes / per / 1e9,
                        pct_roof=100 * (kv_bytes / (PEAK_BW * 1e9)) / per,
                        launch_frac=floor_us / (per * 1e6)))
        del ks, vs, qs
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
    return out


def causal_visible_frac(M, kv_len):
    """Share of the M x kv_len score matrix a causal mask leaves visible.

    The M queries are the last M of kv_len positions, so query i sees
    kv_len - M + 1 + i keys. A fused kernel skips the rest, and crediting
    it for them scored hd=64 at 113% of the ceiling."""
    return (kv_len - (M - 1) / 2) / kv_len


def prefill_attention(m, M, kv_len, strip, rounds, warmup_s, floor_us):
    """Causal GQA attention over an M-token prefill chunk against a
    kv_len prefix — mlx-lm chunks prefill at 2048 (generate.py:316).
    COMPUTE-bound, so scored against the fp16 NA ceiling, not bandwidth.
    At 32k this is ~70% of all prefill FLOPs and has never been scored.

    `pct_visible` is the efficiency: work the causal mask leaves visible,
    over the ceiling. `pct_roof` divides the full rectangle and is kept
    only so old rows stay comparable. It overstates short contexts (by
    1.33x at M=2048, L=4096), so never compare lengths with it."""
    H, KVH, HD = m["heads"], m["kv_heads"], m["hd"]
    qs = [mx.random.normal((1, H, M, HD)).astype(mx.float16) for _ in range(2)]
    k = mx.random.normal((1, KVH, kv_len, HD)).astype(mx.float16)
    v = mx.random.normal((1, KVH, kv_len, HD)).astype(mx.float16)
    mx.eval(qs, k, v)
    scale = HD ** -0.5
    n = max(1, strip // 8)                   # heavy: fewer steps per strip

    def strip_fn():
        q = qs[0]
        for i in range(n):
            o = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale,
                                                     mask="causal")
            q = qs[(i + 1) % 2] + o * MIX
        mx.eval(q)

    med, sig = _time_strips(strip_fn, rounds, warmup_s)
    per = med / n
    flops = 2 * 2 * H * M * kv_len * HD      # QK^T + AV
    return dict(probe=f"prefill_attn_M{M}_L{kv_len}", us=per * 1e6, sigma=sig,
                gbs=0.0, tflops=flops / per / 1e12,
                pct_roof=100 * (flops / (PEAK_T16 * 1e12)) / per,
                pct_visible=(100 * causal_visible_frac(M, kv_len) * flops
                             / (PEAK_T16 * 1e12)) / per,
                launch_frac=floor_us / (per * 1e6))


# ------------------------------------------------------------------------ main

def run(smoke=False):
    strip = 16 if smoke else 64
    rounds = 4 if smoke else 20
    ws = 0.3 if smoke else 1.0
    rows = []

    floor = dispatch_floor(strip * 4, rounds, ws)
    floor_us = floor["graph_us"]
    print(f"dispatch floor  serialized: graph {floor['graph_us']:.2f} us/op, "
          f"raw metal {floor['kernel_us']:.2f} us/op")
    print(f"                pipelined : {floor['pipe_us']:.2f} us/op "
          f"({floor['graph_us']/max(floor['pipe_us'],1e-9):.1f}x cheaper) "
          f"[sigma {100*floor['sigma']:.2f}%]")
    n_disp = 48 * 26
    print(f"  -> {n_disp} dispatches/token costs {n_disp*floor['pipe_us']/1000:.2f} ms "
          f"pipelined vs {n_disp*floor_us/1000:.2f} ms fully serialized")
    print(f"     (measured fixed overhead is 4.02 ms/token -> real decode "
          f"sits between the two)\n")
    rows.append(dict(model="-", probe="dispatch_floor_graph", us=floor["graph_us"],
                     sigma=floor["sigma"], pct_roof=0.0, launch_frac=1.0))
    rows.append(dict(model="-", probe="dispatch_floor_kernel", us=floor["kernel_us"],
                     sigma=floor["sigma"], pct_roof=0.0, launch_frac=1.0))
    rows.append(dict(model="-", probe="dispatch_floor_pipelined", us=floor["pipe_us"],
                     sigma=floor["sigma"], pct_roof=0.0, launch_frac=1.0))

    models = ["coder30b"] if smoke else ["coder30b", "qwen35b", "gptoss20b"]
    for name in models:
        m = MODELS[name]
        for r in small_ops(m, strip, rounds, ws, floor_us):
            rows.append(dict(model=name, **r))
        for kv in ([4096] if smoke else [4096, 32768]):
            rows.append(dict(model=name,
                             **kv_cache_update(m, kv, strip, rounds, ws, floor_us)))
        for M in ([512] if smoke else [512, 2048]):
            for kv in ([4096] if smoke else [4096, 32768]):
                rows.append(dict(model=name,
                                 **prefill_attention(m, M, kv, strip, rounds,
                                                     ws, floor_us)))
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

    hds = [64, 128] if smoke else [64, 96, 128, 192, 256]
    for kv in ([4096] if smoke else [4096, 32768]):
        for r in sdpa_hd_sweep(32, 4, kv, hds, strip, rounds, ws, floor_us):
            rows.append(dict(model="sweep_H32_KVH4", **r))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    with gpu_lock(tag="audit3:op_sweep"):
        rows = run(args.smoke)
    hdr = (f"{'model':<16} {'probe':<24} {'us':>9} {'ops':>4} {'GB/s':>8} "
           f"{'%roof':>7} {'%visible':>9} {'launch':>7} {'sig%':>6}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r.get('model','-'):<16} {r['probe']:<24} {r['us']:>9.2f} "
              f"{r.get('n_ops',1):>4} {r.get('gbs',0):>8.1f} "
              f"{r.get('pct_roof',0):>6.1f}% "
              + (f"{r['pct_visible']:>8.1f}% " if 'pct_visible' in r
                 else f"{'':>9} ")
              + f"{r.get('launch_frac',0):>6.2f} "
              f"{100*r.get('sigma',0):>5.2f}")
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["ts", "model", "probe", "us", "n_ops",
                                           "gbs", "tflops", "pct_roof",
                                           "launch_frac", "sigma",
                                           "pct_visible"],
                            extrasaction="ignore")
        if new:
            wr.writeheader()
        for r in rows:
            wr.writerow(dict(ts=time.strftime("%Y-%m-%dT%H:%M:%S"), **r))
    print(f"\nwrote {len(rows)} rows -> {OUT}")


if __name__ == "__main__":
    main()
