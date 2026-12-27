"""Correctness and performance gate for a candidate prefill-attention kernel.

Serves two consumers that need the same answer:

  a PR to MLX      does a new head-dim instantiation compute the right
                   thing, and is it faster than falling back?
  campaign #3      the fitness function, which must be hostile to a
                   candidate that is fast because it is wrong.

WHAT IT GUARDS AGAINST, and why each check is here rather than assumed.

REFERENCE IS FP32 AND EXPLICIT. Ground truth is softmax(QK'/sqrt(d))V
computed in float32 from the same inputs, not another library call. If
the reference were `mx.fast.scaled_dot_product_attention` then at hd=256
we would be checking the fallback against itself, and any shared bug
would cancel.

BASELINE IS WHAT SHIPS. Speed is scored against
`mx.fast.scaled_dot_product_attention` because that is what a user gets
today. At hd=256 prefill that call IS the unfused fallback, so "beat the
baseline" means "beat no kernel at all", which is the honest bar.

UNALIGNED HOLDOUT SHAPES ARE NOT OPTIONAL. MLX's own kernel branches on
`align_Q = (qL % bq) == 0` and `align_K = (kL % bk) == 0`, so tile-ragged
sequence lengths take a different path. A candidate that handles only
aligned shapes would pass a power-of-two test suite and corrupt real
traffic, where prompts are whatever length the user typed. Holdouts are
deliberately ragged and are never shown to a search loop.

CAUSAL SEMANTICS ARE CHECKED SEPARATELY. With q shorter than k, causal
means q aligns to the END of k. Getting that backwards produces output
that looks plausible and is wrong, and it will not show up in a
no-mask test.

    uv run python -m harness.attn_check            # gate MLX against itself
"""

import time
from dataclasses import dataclass, field

import mlx.core as mx
import numpy as np

# (H, KVH, hd, M, L) — prefill shapes: M is the chunk, L the key prefix.
SEARCH_SHAPES = [
    (16, 2, 256, 2048, 32768),      # qwen3.6-35b, the motivating case
    (16, 2, 256, 512, 8192),
    (32, 4, 256, 1024, 16384),
]
# Never shown to a search loop. Ragged on purpose: none of these divide
# evenly by a 32-row query tile or a 16/32-row key tile.
HOLDOUT_SHAPES = [
    (16, 2, 256, 1000, 9999),
    (16, 2, 256, 33, 4097),         # M below one query tile
    (12, 3, 256, 777, 12345),       # GQA factor 4, all dims ragged
    (16, 2, 192, 1024, 8192),       # a head width with no prefill kernel
]


@dataclass
class Verdict:
    ok: bool = True
    reasons: list = field(default_factory=list)
    perf: dict = field(default_factory=dict)

    def fail(self, why):
        self.ok = False
        self.reasons.append(why)
        return self


def reference(q, k, v, scale, causal):
    """Ground truth in fp32. Deliberately naive: no fusion, no tricks."""
    qf, kf, vf = q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32)
    H, KVH = q.shape[1], k.shape[1]
    if H != KVH:                                   # expand GQA by repetition
        rep = H // KVH
        kf = mx.repeat(kf, rep, axis=1)
        vf = mx.repeat(vf, rep, axis=1)
    scores = (qf @ kf.transpose(0, 1, 3, 2)) * scale
    if causal:
        M, L = q.shape[2], k.shape[2]
        # q occupies the LAST M positions of the length-L sequence
        qi = mx.arange(L - M, L).reshape(M, 1)
        ki = mx.arange(L).reshape(1, L)
        scores = mx.where(ki <= qi, scores, mx.array(-1e30, mx.float32))
    return (mx.softmax(scores, axis=-1) @ vf).astype(q.dtype)


def baseline(q, k, v, scale, causal):
    return mx.fast.scaled_dot_product_attention(
        q, k, v, scale=scale, mask="causal" if causal else None)


def _inputs(shape, rng):
    H, KVH, hd, M, L = shape
    mk = lambda s: mx.array(rng.standard_normal(s, dtype=np.float32)   # noqa: E731
                            ).astype(mx.float16)
    q = mk((1, H, M, hd))
    k = mk((1, KVH, L, hd))
    v = mk((1, KVH, L, hd))
    mx.eval(q, k, v)
    return q, k, v, float(hd) ** -0.5


def check_correctness(candidate, shapes, holdouts, rtol=2e-2, atol=3e-3, seed=0):
    v = Verdict()
    rng = np.random.default_rng(seed)
    for tag, group in (("search", shapes), ("HOLDOUT", holdouts)):
        for shape in group:
            q, k, kv, scale = _inputs(shape, rng)
            for causal in (False, True):
                lbl = f"{tag}{shape} causal={causal}"
                try:
                    got = candidate(q, k, kv, scale, causal)
                    mx.eval(got)
                except Exception as e:  # noqa: BLE001
                    v.fail(f"{lbl}: raised {type(e).__name__}: {e}")
                    continue
                want = reference(q, k, kv, scale, causal)
                mx.eval(want)
                g, w = np.array(got, copy=False), np.array(want, copy=False)
                if g.shape != w.shape:
                    v.fail(f"{lbl}: shape {g.shape} != {w.shape}")
                    continue
                if not np.isfinite(g).all():
                    v.fail(f"{lbl}: NaN/Inf in output")
                    continue
                if not np.allclose(g, w, rtol=rtol, atol=atol):
                    bad = float(np.max(np.abs(g.astype(np.float32)
                                              - w.astype(np.float32))))
                    v.fail(f"{lbl}: mismatch, max_abs_err={bad:.3e}")
                    continue
                again = candidate(q, k, kv, scale, causal)
                mx.eval(again)
                if not np.array_equal(g, np.array(again, copy=False)):
                    v.fail(f"{lbl}: nondeterministic across runs")
    return v


def _time(fn, q, k, v, scale, causal, rounds=8):
    for _ in range(2):                       # warmup: first call compiles
        mx.eval(fn(q, k, v, scale, causal))
    mx.synchronize()
    ts = []
    for _ in range(rounds):
        mx.synchronize()
        t0 = time.perf_counter()
        mx.eval(fn(q, k, v, scale, causal))
        mx.synchronize()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2]


def check_perf(candidate, shapes, ceiling_tflops, rounds=8, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    for shape in shapes:
        H, KVH, hd, M, L = shape
        q, k, v, scale = _inputs(shape, rng)
        for causal in (False, True):
            frac = (L - M / 2) / L if causal else 1.0
            flops = 2 * 2 * H * M * L * hd * frac
            tb = _time(baseline, q, k, v, scale, causal, rounds)
            tc = _time(candidate, q, k, v, scale, causal, rounds)
            out.append(dict(shape=shape, causal=causal,
                            baseline_tflops=flops / tb / 1e12,
                            cand_tflops=flops / tc / 1e12,
                            baseline_pct=100 * flops / tb / 1e12 / ceiling_tflops,
                            cand_pct=100 * flops / tc / 1e12 / ceiling_tflops,
                            speedup=tb / tc))
        del q, k, v
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
    return out


def gate(candidate, ceiling_tflops, shapes=None, holdouts=None, quiet=False):
    """Correctness first: a fast wrong kernel scores nothing."""
    shapes = shapes or SEARCH_SHAPES
    holdouts = holdouts or HOLDOUT_SHAPES
    v = check_correctness(candidate, shapes, holdouts)
    if not v.ok:
        if not quiet:
            print("CORRECTNESS FAILED")
            for r in v.reasons:
                print(f"  {r}")
        return v
    v.perf = check_perf(candidate, shapes, ceiling_tflops)
    if not quiet:
        print("correctness PASS "
              f"({len(shapes)} search + {len(holdouts)} holdout shapes, "
              "both mask modes, fp32 reference)\n")
        print(f"{'shape':<28} {'mask':>7} {'baseline':>16} {'candidate':>16} "
              f"{'speedup':>8}")
        print("-" * 80)
        for r in v.perf:
            H, KVH, hd, M, L = r["shape"]
            print(f"H{H}/KV{KVH}/hd{hd} M{M} L{L}".ljust(28)
                  + f"{'causal' if r['causal'] else 'none':>7}"
                  + f"{r['baseline_tflops']:>9.2f}TF {r['baseline_pct']:>4.0f}%"
                  + f"{r['cand_tflops']:>9.2f}TF {r['cand_pct']:>4.0f}%"
                  + f"{r['speedup']:>8.2f}x")
    return v


if __name__ == "__main__":
    import sys
    sys.path.insert(0, __file__.rsplit("/", 2)[0])
    from audit.shapes import PEAK_T16
    from harness.nax_check import require_nax
    require_nax()

    # Gate MLX against itself. Correctness must pass and speedup must be
    # 1.00x, which is how we know the harness measures what it claims.
    print("self-test: MLX's own sdpa as the candidate\n")
    gate(baseline, PEAK_T16)
