"""Phase 2 audit: MLX ops at product shapes, scored vs measured rooflines.

Decode ops scored as MBU (% of 120.4 GB/s); prefill ops as % of 15.4
TFLOPS (NA fp16 ceiling). Two MoE decode variants where possible:
naive per-expert loop vs grouped gather_qmm — the gap between them is
itself an audit finding.
"""

import mlx.core as mx

from audit.shapes import (MODELS, BPW_Q4, PEAK_BW, PEAK_T16,
                          expert_gemv_shapes, attn_proj_shapes)
from harness.timing import time_kernel

GROUP = 64
BITS = 4


def _q(out_dim, in_dim):
    w = mx.random.normal((out_dim, in_dim)).astype(mx.float16) * 0.05
    return mx.quantize(w, group_size=GROUP, bits=BITS)


def _qmm(x, qw):
    w, s, b = qw
    return mx.quantized_matmul(x, w, s, b, transpose=True,
                               group_size=GROUP, bits=BITS)


def moe_decode_loop(m, iters, ws):
    """Naive: `used` experts x 3 GEMVs, sequential calls (llama.cpp-like)."""
    shapes = expert_gemv_shapes(m)
    experts = [[_q(o, i) for o, i in shapes] for _ in range(m["used"])]
    x_d = mx.random.normal((1, m["d"])).astype(mx.float16)
    x_f = mx.random.normal((1, m["ff"])).astype(mx.float16)
    mx.eval(x_d, x_f, experts)

    def fn():
        outs = []
        for e in experts:
            outs.append(_qmm(x_d, e[0]))
            outs.append(_qmm(x_d, e[1]))
            outs.append(_qmm(x_f, e[2]))
        return mx.concatenate([o.flatten() for o in outs])

    r = time_kernel(fn, iters=iters, warmup=5, warmup_seconds=ws)
    nbytes = sum(o * i for o, i in shapes) * m["used"] * BPW_Q4
    return nbytes / r["median_s"] / 1e9, r["iqr_rel"]


def moe_decode_gather(m, iters, ws):
    """Grouped: one gather_qmm over stacked experts (MLX's MoE path)."""
    o_dim, i_dim = m["ff"], m["d"]
    w = mx.random.normal((m["experts"], o_dim, i_dim)).astype(mx.float16) * 0.05
    wq, s, b = mx.quantize(w, group_size=GROUP, bits=BITS)
    x = mx.random.normal((1, 1, i_dim)).astype(mx.float16)
    idx = mx.array([[list(range(m["used"]))]], dtype=mx.uint32)
    mx.eval(wq, s, b, x, idx)

    def fn():
        return mx.gather_qmm(x, wq, s, b, rhs_indices=idx, transpose=True,
                             group_size=GROUP, bits=BITS)

    r = time_kernel(fn, iters=iters, warmup=5, warmup_seconds=ws)
    nbytes = o_dim * i_dim * m["used"] * BPW_Q4
    return nbytes / r["median_s"] / 1e9, r["iqr_rel"]


def attn_proj_decode(m, iters, ws):
    projs = [_q(o, i) for o, i in attn_proj_shapes(m)]
    xs = [mx.random.normal((1, i)).astype(mx.float16)
          for _, i in attn_proj_shapes(m)]
    mx.eval(projs, xs)

    def fn():
        return mx.concatenate([_qmm(x, p).flatten()
                               for x, p in zip(xs, projs)])

    r = time_kernel(fn, iters=iters, warmup=5, warmup_seconds=ws)
    nbytes = sum(o * i for o, i in attn_proj_shapes(m)) * BPW_Q4
    return nbytes / r["median_s"] / 1e9, r["iqr_rel"]


def sdpa_decode(m, kv_len, iters, ws):
    q = mx.random.normal((1, m["heads"], 1, m["hd"])).astype(mx.float16)
    k = mx.random.normal((1, m["kv_heads"], kv_len, m["hd"])).astype(mx.float16)
    v = mx.random.normal((1, m["kv_heads"], kv_len, m["hd"])).astype(mx.float16)
    mx.eval(q, k, v)

    def fn():
        return mx.fast.scaled_dot_product_attention(
            q, k, v, scale=m["hd"] ** -0.5)

    r = time_kernel(fn, iters=iters, warmup=5, warmup_seconds=ws)
    nbytes = 2 * m["kv_heads"] * kv_len * m["hd"] * 2  # K+V fp16 reads
    return nbytes / r["median_s"] / 1e9, r["iqr_rel"]


def prefill_qmm(m, M, iters, ws):
    qk = m["heads"] * m["hd"]
    qw = _q(qk, m["d"])
    x = mx.random.normal((M, m["d"])).astype(mx.float16)
    mx.eval(qw, x)

    def fn():
        return _qmm(x, qw)

    r = time_kernel(fn, iters=iters, warmup=5, warmup_seconds=ws)
    tflops = 2.0 * M * m["d"] * qk / r["median_s"] / 1e12
    return tflops, r["iqr_rel"]


def run(smoke: bool = False):
    iters = 6 if smoke else 25
    ws = 0.3 if smoke else 1.5
    rows = []

    def add(model, probe, val, unit, ceil, iqr):
        rows.append(dict(model=model, probe=probe, value=val, unit=unit,
                         pct=100 * val / ceil, iqr=iqr))

    for name, m in MODELS.items():
        gbs, iqr = moe_decode_loop(m, iters, ws)
        add(name, "moe_dec_loop", gbs, "GB/s", PEAK_BW, iqr)
        try:
            gbs, iqr = moe_decode_gather(m, iters, ws)
            add(name, "moe_dec_gather", gbs, "GB/s", PEAK_BW, iqr)
        except Exception as e:  # noqa: BLE001
            rows.append(dict(model=name, probe="moe_dec_gather", value=0,
                             unit=f"ERR:{type(e).__name__}", pct=0, iqr=0))
        gbs, iqr = attn_proj_decode(m, iters, ws)
        add(name, "attn_proj_dec", gbs, "GB/s", PEAK_BW, iqr)
        for kv in ([4096] if smoke else [4096, 32768]):
            gbs, iqr = sdpa_decode(m, kv, iters, ws)
            add(name, f"sdpa_dec_{kv}", gbs, "GB/s", PEAK_BW, iqr)
        for M in ([512] if smoke else [512, 2048]):
            tf, iqr = prefill_qmm(m, M, iters, ws)
            add(name, f"prefill_qmm_{M}", tf, "TFLOPS", PEAK_T16, iqr)
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
    return rows


def main(smoke=False):
    from harness.nax_check import require_nax
    require_nax()
    print(f"{'model':<10} {'probe':<16} {'value':>8} {'unit':>7} {'%roof':>6} {'iqr%':>5}")
    for r in run(smoke):
        print(f"{r['model']:<10} {r['probe']:<16} {r['value']:>8.2f} "
              f"{r['unit']:>7} {r['pct']:>6.1f} {r['iqr']*100:>5.1f}")


if __name__ == "__main__":
    import sys
    main(smoke="--smoke" in sys.argv)
