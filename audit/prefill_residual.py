"""Close the prefill TTFT budget bottom-up: price every non-GEMM op.

The ladder fit (2026-07-27) says the unmodelled residual is PER-TOKEN
(0.60 ms/token; per-chunk overhead is only ~9 ms/chunk = 0.3s), and
~0.30 ms/token of it is not GEMM, attention, or routed experts. This
module prices each remaining per-token op at the REAL serving shape
(chunk M=1024, qwen3.6-35b dims) in dependent chains, multiplies by its
per-model count, and compares the sum against the fitted residual.

Counts per chunk (40 layers: 30 GDN + 10 attention, MoE on all 40):
  rms_norm(d=2048)        2/layer + q/k norms on attention layers
  conv1d depthwise        30 (GDN layers)
  gated_delta_update      30 (the sequential recurrence kernel)
  rope                    10 (attention layers)
  router softmax+argpart  40
  gather_sort argsort     40 (argsort of M*topk indices)
  sigmoid-gate multiply   70 (GDN z-gate 30 + attn out-gate 10 + shared 40... counted explicitly below)
  residual adds           80

    uv run python -m audit.prefill_residual [--smoke]
"""

import argparse

import mlx.core as mx
import numpy as np

from audit.chain_audit import _time_strips
from harness.gpulock import gpu_lock

D, VOCAB = 2048, 248320
M = 1024                      # serving chunk after the 2026-07-27 ladder
E, TOPK = 256, 8
NL, NL_GDN, NL_ATTN = 40, 30, 10
# GDN dims from config.json
GDN_KDIM, GDN_VDIM, GDN_HK, GDN_HV, GDN_DK, GDN_DV = 2048, 4096, 16, 32, 128, 128
CONV_DIM, CONV_K = 2 * GDN_KDIM + GDN_VDIM, 4


def chain(fn, x0, n, rounds, ws):
    def strip():
        x = x0
        for _ in range(n):
            x = fn(x)
        mx.eval(x)
    strip()
    mx.synchronize()
    med, sig = _time_strips(strip, rounds, ws)
    return med / n, sig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    n = 4 if args.smoke else 16
    rounds = 3 if args.smoke else 8
    ws = 0.2 if args.smoke else 0.5
    rng = np.random.default_rng(0)
    mk16 = lambda *s: mx.array(rng.standard_normal(s, dtype=np.float32)  # noqa: E731
                               ).astype(mx.bfloat16)

    rows = []

    def add(name, per_call_s, sig, count_per_chunk, note=""):
        per_chunk = per_call_s * count_per_chunk
        total = per_chunk * 32                      # 32 chunks at 32k/1024
        rows.append((name, per_call_s, count_per_chunk, total, sig, note))

    with gpu_lock(tag="prefill_residual"):
        x = mk16(1, M, D)
        w = mk16(D)
        mx.eval(x, w)

        # rms_norm at (M, D)
        t, s = chain(lambda a: mx.fast.rms_norm(a, w, 1e-6), x, n, rounds, ws)
        add("rms_norm(M,2048)", t, s, 2 * NL + 2 * NL_ATTN)

        # rope on attention q/k (partial rotary 64 dims of 256)
        q = mk16(1, 16, M, 256)
        rope = lambda a: mx.fast.rope(a, 64, traditional=False,   # noqa: E731
                                      base=1e7, scale=1.0, offset=0)
        t, s = chain(rope, q, n, rounds, ws)
        add("rope(q or k)", t, s, 2 * NL_ATTN)

        # conv1d depthwise over the chunk (GDN)
        cx = mk16(1, M + CONV_K - 1, CONV_DIM)
        cw = mk16(CONV_DIM, CONV_K, 1)
        mx.eval(cx, cw)
        t, s = chain(lambda a: mx.conv1d(a, cw, groups=CONV_DIM), cx, n, rounds, ws)
        add("conv1d(GDN)", t, s, NL_GDN)

        # gated delta recurrence at chunk length M — the sequential kernel
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__)))))
        from importlib import import_module
        gd = import_module("mlx_lm.models.gated_delta")
        qg = mk16(1, M, GDN_HK, GDN_DK)
        kg = mk16(1, M, GDN_HK, GDN_DK)
        vg = mk16(1, M, GDN_HV, GDN_DV)
        a_ = mk16(1, M, GDN_HV)
        b_ = mk16(1, M, GDN_HV)
        Al = mx.zeros((GDN_HV,), dtype=mx.float32)
        dtb = mx.ones((GDN_HV,))
        st = mx.zeros((1, GDN_HV, GDN_DV, GDN_DK), dtype=mx.float32)
        mx.eval(qg, kg, vg, a_, b_, Al, dtb, st)

        def gdn_step(v_in):
            y, _ = gd.gated_delta_update(qg, kg, v_in, a_, b_, Al, dtb, st,
                                         None, use_kernel=True)
            return v_in + y * 1e-6
        t, s = chain(gdn_step, vg, max(1, n // 4), rounds, ws)
        add("gated_delta(M chunk)", t, s, NL_GDN)

        # router: softmax + argpartition + take_along_axis at (M, E)
        g = mk16(M, E)
        def router(a):
            p = mx.softmax(a, axis=-1, precise=True)
            idx = mx.argpartition(p, kth=-TOPK, axis=-1)[..., -TOPK:]
            sc = mx.take_along_axis(p, idx, axis=-1)
            return a + sc.sum(axis=-1, keepdims=True) * 1e-6
        t, s = chain(router, g, n, rounds, ws)
        add("router block", t, s, NL)

        # gather_sort: argsort of M*TOPK indices + inverse
        idx0 = mx.array(rng.integers(0, E, (M * TOPK,)).astype(np.uint32))
        mx.eval(idx0)
        def gsort(a):
            o = mx.argsort(a)
            inv = mx.argsort(o)
            return mx.take(a, inv)
        t, s = chain(gsort, idx0, n, rounds, ws)
        add("gather_sort argsorts", t, s, NL)

        # sigmoid gate + multiply at (M, D)-ish
        z = mk16(1, M, 4096)
        t, s = chain(lambda a: a * mx.sigmoid(a), z, n, rounds, ws)
        add("sigmoid-gate mul", t, s, NL_GDN + NL_ATTN + NL)

        # residual add at (M, D)
        t, s = chain(lambda a: a + a * 1e-6, x, n, rounds, ws)
        add("residual add", t, s, 2 * NL)

        # RMSNormGated precise swiglu (GDN out-norm, fp32 upcast)
        h = mk16(1, M, GDN_HV, GDN_DV)
        wn = mx.ones((GDN_DV,))
        def gated_norm(a):
            xn = mx.fast.rms_norm(a, wn, 1e-6)
            gate = mx.sigmoid(a.astype(mx.float32)) * a.astype(mx.float32)
            return (gate * xn.astype(mx.float32)).astype(a.dtype)
        t, s = chain(gated_norm, h, n, rounds, ws)
        add("gated out-norm (fp32)", t, s, NL_GDN)

    print(f"{'op':<24}{'per-call':>10}{'x/chunk':>9}{'32k total':>11}{'sigma':>8}")
    print("-" * 64)
    tot = 0.0
    for name, t, c, total, sig, note in sorted(rows, key=lambda r: -r[3]):
        tot += total
        print(f"{name:<24}{t*1e6:>8.0f}us{c:>9}{total:>10.2f}s{100*sig:>7.1f}%")
    print("-" * 64)
    print(f"{'SUM':<24}{'':>10}{'':>9}{tot:>10.2f}s")
    print(f"\nfitted non-GEMM residual at 32k/1024: ~9.8s "
          f"(0.30 ms/token x 32760)")
    print(f"explained: {100*tot/9.8:.0f}%")


if __name__ == "__main__":
    main()
