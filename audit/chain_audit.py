"""Audit v2: op suite re-measured under DEPENDENT-chain execution.

Why: every audit-v1 number was single-call. Fitness v2 work (2026-07-24)
proved that regime conflates per-dispatch latency with kernel
efficiency: MoE-FFN "38-45% MBU" became ~87-92% under chained
execution — the serving-relevant regime, since decode is a dependency
chain (layer n+1 needs layer n's output). This module re-measures the
opportunity map the same way so surviving headroom is real.

Method per probe:
- strip of STRIP steps; step i+1's input mixes step i's output with a
  1e-6 coefficient (true data dependency, negligible numerics).
- weight/KV buffers ROTATE across R distinct copies so the SLC cannot
  serve repeats that real serving (40 layers cycling) would miss.
- paired nothing: this is an absolute audit (GB/s or TFLOPS vs
  roofline); sigma = rel. standard error of the median strip time.

Smoke: uv run python -m audit.chain_audit --smoke
"""

import statistics
import time

import mlx.core as mx
import numpy as np

from audit.shapes import MODELS, BPW_Q4, PEAK_BW, PEAK_T16, attn_proj_shapes

GROUP, BITS = 64, 4
MIX = 1e-6


def _q(shape, scale=0.05):
    w = mx.random.normal(shape).astype(mx.float16) * scale
    out = mx.quantize(w, group_size=GROUP, bits=BITS)
    mx.eval(out)
    del w
    return out


def _time_strips(strip, rounds, warmup_s):
    strip(); strip()
    mx.synchronize()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < warmup_s:
        strip()
        mx.synchronize()
    samples = []
    for _ in range(rounds):
        mx.synchronize()
        t0 = time.perf_counter()
        strip()
        mx.synchronize()
        samples.append(time.perf_counter() - t0)
    med = statistics.median(samples)
    sem = (statistics.stdev(samples) / len(samples) ** 0.5
           if len(samples) > 1 else 0.0)
    return med, 1.2533 * sem / med


def moe_ffn_chain(m, strip, rounds, warmup_s, rng):
    """gather_qmm MoE-FFN block, chained. Fresh idx per step defeats
    expert-reuse caching (stack >> SLC)."""
    E, D, F, k = m["experts"], m["d"], m["ff"], m["used"]
    gate, up, down = _q((E, F, D)), _q((E, F, D)), _q((E, D, F))
    xs = [mx.array(rng.standard_normal((1, 1, D), dtype=np.float32)
                   ).astype(mx.float16) for _ in range(strip)]
    idxs = [mx.array(rng.choice(E, size=(1, 1, k), replace=False)
                     .astype(np.uint32)) for _ in range(strip)]
    probs = [mx.array((p := rng.random((1, 1, k), dtype=np.float32))
                      / p.sum()).astype(mx.float16) for _ in range(strip)]
    mx.eval(xs, idxs, probs)

    def step(x, idx, pr):
        xk = mx.expand_dims(x, 2)
        g = mx.gather_qmm(xk, *gate, rhs_indices=idx, transpose=True,
                          group_size=GROUP, bits=BITS)
        u = mx.gather_qmm(xk, *up, rhs_indices=idx, transpose=True,
                          group_size=GROUP, bits=BITS)
        h = g * mx.sigmoid(g) * u
        y = mx.gather_qmm(h, *down, rhs_indices=idx, transpose=True,
                          group_size=GROUP, bits=BITS)
        w = pr.reshape(1, 1, -1, 1, 1).astype(y.dtype)
        return (y * w).sum(axis=2).squeeze(2)

    def strip_fn():
        x = xs[0]
        for i in range(strip):
            y = step(x, idxs[i], probs[i])
            x = xs[(i + 1) % strip] + y.reshape(1, 1, D) * MIX
        mx.eval(x)

    med, sig = _time_strips(strip_fn, rounds, warmup_s)
    gbs = strip * k * 3 * F * D * BPW_Q4 / med / 1e9
    return gbs, sig


def sdpa_chain(m, kv_len, strip, rounds, warmup_s, rng, rot=None):
    """sdpa decode, chained via q; K/V rotate across R copies so the
    SLC cannot serve what real serving (distinct layers) would miss."""
    H, KV, HD = m["heads"], m["kv_heads"], m["hd"]
    kv_bytes = 2 * KV * kv_len * HD * 2
    R = rot if rot is not None else max(2, int(48e6 // kv_bytes) + 1)
    ks = [mx.random.normal((1, KV, kv_len, HD)).astype(mx.float16)
          for _ in range(R)]
    vs = [mx.random.normal((1, KV, kv_len, HD)).astype(mx.float16)
          for _ in range(R)]
    qs = [mx.random.normal((1, H, 1, HD)).astype(mx.float16)
          for _ in range(strip)]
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
    gbs = strip * kv_bytes / med / 1e9
    return gbs, sig


def attn_proj_chain(m, strip, rounds, warmup_s, rng, rot=3):
    """q/k/v/o projections (4 quantized GEMVs), chained via o-proj
    output; weight sets rotate across `rot` copies (defeat SLC reuse
    that per-layer weights would not get)."""
    shapes = attn_proj_shapes(m)          # [(qk,d),(kv,d),(kv,d),(d,qk)]
    d, qk = m["d"], m["heads"] * m["hd"]
    sets = [[_q(s) for s in shapes] for _ in range(rot)]
    xs = [mx.array(rng.standard_normal((1, d), dtype=np.float32)
                   ).astype(mx.float16) for _ in range(strip)]
    mx.eval(sets, xs)

    def qmm(x, w):
        return mx.quantized_matmul(x, *w, transpose=True,
                                   group_size=GROUP, bits=BITS)

    def strip_fn():
        x = xs[0]
        for i in range(strip):
            ws = sets[i % rot]
            qo = qmm(x, ws[0])
            ko = qmm(x, ws[1])
            vo = qmm(x, ws[2])
            oo = qmm(qo, ws[3])           # o-proj consumes q output
            x = (xs[(i + 1) % strip]
                 + (oo + ko.sum() * 0 + vo.sum() * 0) * MIX)
        mx.eval(x)

    med, sig = _time_strips(strip_fn, rounds, warmup_s)
    nbytes = sum(a * b for a, b in shapes) * BPW_Q4
    gbs = strip * nbytes / med / 1e9
    return gbs, sig


def prefill_chain(m, M, strip, rounds, warmup_s, rng, rot=4):
    """prefill qmm (M tokens), chained via output columns; weights
    rotate. Compute-bound: returns TFLOPS."""
    d, qk = m["d"], m["heads"] * m["hd"]
    ws = [_q((qk, d)) for _ in range(rot)]
    xs = [mx.random.normal((M, d)).astype(mx.float16) for _ in range(strip)]
    mx.eval(ws, xs)

    def strip_fn():
        x = xs[0]
        for i in range(strip):
            y = mx.quantized_matmul(x, *ws[i % rot], transpose=True,
                                    group_size=GROUP, bits=BITS)
            x = xs[(i + 1) % strip] + y[:, :d] * MIX
        mx.eval(x)

    med, sig = _time_strips(strip_fn, rounds, warmup_s)
    tflops = strip * 2.0 * M * d * qk / med / 1e12
    return tflops, sig


def run(smoke=False):
    strip = 16 if smoke else 64
    pstrip = 4 if smoke else 8            # prefill strips are heavy
    rounds = 4 if smoke else 20
    ws = 0.3 if smoke else 1.0
    rng = np.random.default_rng()
    rows = []

    def add(model, probe, val, unit, ceil, sig):
        rows.append(dict(model=model, probe=probe, value=val, unit=unit,
                         pct=100 * val / ceil, sigma=sig))

    for name, m in MODELS.items():
        g, s = moe_ffn_chain(m, strip, rounds, ws, rng)
        add(name, "moe_ffn_chain", g, "GB/s", PEAK_BW, s)
        for kv in ([4096] if smoke else [4096, 32768]):
            g, s = sdpa_chain(m, kv, strip, rounds, ws, rng)
            add(name, f"sdpa_chain_{kv}", g, "GB/s", PEAK_BW, s)
        g, s = attn_proj_chain(m, strip, rounds, ws, rng)
        add(name, "attn_proj_chain", g, "GB/s", PEAK_BW, s)
        for M in ([512] if smoke else [512, 2048]):
            t, s = prefill_chain(m, M, pstrip, rounds, ws, rng)
            add(name, f"prefill_chain_{M}", t, "TFLOPS", PEAK_T16, s)
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
    return rows


def main(smoke=False):
    from harness.nax_check import require_nax
    require_nax()
    print(f"{'model':<10} {'probe':<18} {'value':>8} {'unit':>7} "
          f"{'%roof':>6} {'sig%':>5}")
    for r in run(smoke):
        print(f"{r['model']:<10} {r['probe']:<18} {r['value']:>8.2f} "
              f"{r['unit']:>7} {r['pct']:>6.1f} {100*r['sigma']:>5.2f}")


if __name__ == "__main__":
    import sys
    main(smoke="--smoke" in sys.argv)
