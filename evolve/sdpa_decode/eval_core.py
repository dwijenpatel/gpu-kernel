"""Campaign #2 eval core: sdpa decode vs mx.fast.sdpa.

Contract (see initial_program.py): sdpa_decode(q, k, v, scale) -> out
  q: (1, H, 1, hd) fp16;  k, v: (1, KVH, L, hd) fp16 (GQA, H % KVH == 0)
  out: (1, H, 1, hd) fp16 == softmax(q@k^T * scale) @ v, fp32-accurate.
  L is ARBITRARY (KV caches grow one token at a time) — holdouts use
  non-round lengths. Must be bit-deterministic across calls (no float
  atomics; deterministic reduction trees only).

Fitness (v2.1 pattern, adapted from the MoE campaign):
- strips of STRIP dependent steps (q_{i+1} mixes out_i; K/V rotate
  across R buffers so the SLC can't serve repeats real serving misses)
- BLOCKS alternating candidate/baseline strip timings; speedup =
  median of block ratios; sigma from block spread
- champion defense: candidate beating best-so-far by >max(2sigma, 1%)
  is re-measured in 3 spaced independent blocks; WORST re-run is the
  score.
combined_score = geomean speedup over the three product shapes.
kv_eff_pct (32k GB/s vs roofline) is the MAP-Elites feature dim.
"""

import hashlib
import importlib.util
import json
import math
import os
import statistics
import time
import traceback

import mlx.core as mx
import numpy as np

from openevolve.evaluation_result import EvaluationResult

PEAK_BW = 120.4
MIX = 1e-6

# (tag, H, KVH, hd, L) — timed product shapes (audit v2 weak regimes)
PRODUCT_SHAPES = [
    ("qwen_32k", 16, 2, 256, 32768),
    ("qwen_4k", 16, 2, 256, 4096),
    ("gptoss_4k", 64, 8, 64, 4096),
]
# correctness-only; never in prompts. Odd L catches L-alignment cheats.
HOLDOUT_SHAPES = [
    ("h_mid", 16, 2, 256, 8192),
    ("h_gqa4", 32, 4, 128, 2048),
    ("h_oddL", 16, 2, 256, 5023),
    ("h_oddL2", 64, 8, 64, 1337),
]
TINY = ("tiny", 8, 2, 64, 257)

STRIP = 64
BLOCKS = 6
DEFENSE_BLOCKS = 3
DEFENSE_GAP_S = 20.0
MIN_MARGIN = 0.01

TELEMETRY = os.path.join(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))), "telemetry", "evolve.jsonl")
BEST_FILE = os.path.join(os.path.dirname(TELEMETRY), ".sdpa_best")

_buffers = {}


def _kv(H, KVH, hd, L, strip=STRIP):
    """Rotating K/V buffers + fresh q chain inputs, cached per shape."""
    key = (H, KVH, hd, L)
    if key not in _buffers:
        kv_bytes = 2 * KVH * L * hd * 2
        R = max(2, int(48e6 // kv_bytes) + 1)
        ks = [mx.random.normal((1, KVH, L, hd)).astype(mx.float16)
              for _ in range(R)]
        vs = [mx.random.normal((1, KVH, L, hd)).astype(mx.float16)
              for _ in range(R)]
        mx.eval(ks, vs)
        _buffers[key] = (ks, vs, R)
    return _buffers[key]


def _fresh_qs(rng, H, hd, n):
    qs = [mx.array(rng.standard_normal((1, H, 1, hd), dtype=np.float32)
                   ).astype(mx.float16) for _ in range(n)]
    mx.eval(qs)
    return qs


def _reference(q, k, v, scale):
    """fp32 attention, GQA-aware."""
    H = q.shape[1]
    KVH = k.shape[1]
    rep = H // KVH
    qf = q.astype(mx.float32)
    kf = mx.repeat(k.astype(mx.float32), rep, axis=1)
    vf = mx.repeat(v.astype(mx.float32), rep, axis=1)
    s = (qf @ kf.transpose(0, 1, 3, 2)) * scale
    w = mx.softmax(s, axis=-1)
    out = w @ vf
    mx.eval(out)
    return out


def _load(program_path):
    spec = importlib.util.spec_from_file_location("candidate", program_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, "sdpa_decode", None)
    if fn is None:
        raise AttributeError("program must define sdpa_decode(q, k, v, scale)")
    return fn


def _check(fn, tag, H, KVH, hd, L, rng):
    ks, vs, _ = _kv(H, KVH, hd, L, strip=4)
    q = _fresh_qs(rng, H, hd, 1)[0]
    scale = hd ** -0.5
    try:
        got = fn(q, ks[0], vs[0], scale)
        mx.eval(got)
    except Exception as e:  # noqa: BLE001 — any crash is a failure
        return f"{tag}: raised {type(e).__name__}: {e}"
    ref = _reference(q, ks[0], vs[0], scale)
    g, w = np.array(got.astype(mx.float32)), np.array(ref)
    if g.shape != w.shape:
        return f"{tag}: shape {g.shape} != expected {w.shape}"
    if not np.isfinite(g).all():
        return f"{tag}: NaN/Inf in output"
    tol = 2e-2 * max(1.0, float(np.abs(w).max()))
    err = float(np.max(np.abs(g - w)))
    if err > tol:
        return f"{tag}: mismatch, max_abs_err={err:.3e} (tol {tol:.1e})"
    got2 = fn(q, ks[0], vs[0], scale)
    mx.eval(got2)
    if not np.array_equal(g, np.array(got2.astype(mx.float32))):
        return f"{tag}: nondeterministic across runs (bit-exact repeat required)"
    return None


def _strip_time(fn, qs, ks, vs, R, scale):
    q = qs[0]
    n = len(qs)
    mx.synchronize()
    t0 = time.perf_counter()
    for i in range(n):
        o = fn(q, ks[i % R], vs[i % R], scale)
        q = qs[(i + 1) % n] + o * MIX
    mx.eval(q)
    mx.synchronize()
    return time.perf_counter() - t0


def _baseline(q, k, v, scale):
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)


def _paired_blocks(fn, H, KVH, hd, L, rng, blocks=BLOCKS):
    ks, vs, R = _kv(H, KVH, hd, L)
    qs = _fresh_qs(rng, H, hd, STRIP)
    scale = hd ** -0.5
    for f in (fn, _baseline):
        _strip_time(f, qs[:8], ks, vs, R, scale)   # warmup
    ratios, cand_ts = [], []
    for b in range(blocks):
        order = (fn, _baseline) if b % 2 == 0 else (_baseline, fn)
        t_first = _strip_time(order[0], qs, ks, vs, R, scale)
        t_second = _strip_time(order[1], qs, ks, vs, R, scale)
        tc, tb = (t_first, t_second) if b % 2 == 0 else (t_second, t_first)
        cand_ts.append(tc)
        ratios.append(tc / max(tb, 1e-12))
    med = statistics.median(ratios)
    sem = (statistics.stdev(ratios) / len(ratios) ** 0.5
           if len(ratios) > 1 else 0.0)
    speedup = 1.0 / med
    sigma_rel = 1.2533 * sem / med
    gbs = STRIP * 2 * KVH * L * hd * 2 / statistics.median(cand_ts) / 1e9
    return speedup, sigma_rel, gbs


def _log_eval(program_path, stage, metrics, artifacts):
    try:
        code = open(program_path).read()
        with open(TELEMETRY, "a") as f:
            f.write(json.dumps(dict(
                ts=time.strftime("%Y-%m-%dT%H:%M:%S"), campaign="sdpa_decode",
                stage=stage,
                code_sha=hashlib.sha256(code.encode()).hexdigest()[:12],
                code_chars=len(code), metrics=metrics,
                fail={k: str(v)[-400:] for k, v in (artifacts or {}).items()
                      if k.endswith("_failure")} or None)) + "\n")
    except Exception:  # noqa: BLE001 — telemetry never blocks
        pass


def _best_so_far():
    try:
        return float(open(BEST_FILE).read().strip())
    except Exception:
        return 1.0


FAIL0 = {"combined_score": 0.0, "stage1_ok": 0.0, "kv_eff_pct": 0.0}


def evaluate_stage1(program_path):
    try:
        fn = _load(program_path)
        fail = _check(fn, *TINY, np.random.default_rng())
        if fail:
            res = EvaluationResult(metrics=dict(FAIL0),
                                   artifacts={"stage1_failure": fail})
        else:
            res = EvaluationResult(metrics={"combined_score": 1.0,
                                            "stage1_ok": 1.0})
    except Exception:
        res = EvaluationResult(
            metrics=dict(FAIL0),
            artifacts={"stage1_failure": traceback.format_exc()[-2000:]})
    if res.metrics.get("stage1_ok", 0.0) < 1.0:
        _log_eval(program_path, "stage1", res.metrics, res.artifacts)
    return res


def evaluate(program_path):
    try:
        fn = _load(program_path)
    except Exception:
        res = EvaluationResult(
            metrics=dict(FAIL0),
            artifacts={"load_failure": traceback.format_exc()[-2000:]})
        _log_eval(program_path, "load", res.metrics, res.artifacts)
        return res

    rng = np.random.default_rng()
    for tag, H, KVH, hd, L in PRODUCT_SHAPES + HOLDOUT_SHAPES:
        fail = _check(fn, tag, H, KVH, hd, L, rng)
        if fail:
            if any(t[0] == tag for t in HOLDOUT_SHAPES):
                fail = "hidden holdout shape:" + fail.split(":", 1)[1]
            res = EvaluationResult(metrics=dict(FAIL0),
                                   artifacts={"correctness_failure": fail})
            _log_eval(program_path, "verify", res.metrics, res.artifacts)
            return res

    def _measure(blocks, gap_s=0.0):
        m, ln, sigs = {}, [], []
        for tag, H, KVH, hd, L in PRODUCT_SHAPES:
            if gap_s:
                time.sleep(gap_s)
            sp, sig, gbs = _paired_blocks(fn, H, KVH, hd, L, rng, blocks)
            m[f"speedup_{tag}"] = sp
            m[f"gbs_{tag}"] = gbs
            sigs.append(sig)
            ln.append(f"{tag} (H={H} KVH={KVH} hd={hd} L={L}): "
                      f"speedup {sp:.4f}x vs mx.fast.sdpa (sigma {sig:.2%}), "
                      f"{gbs:.1f} GB/s = {100 * gbs / PEAK_BW:.1f}% of the "
                      f"{PEAK_BW} GB/s roofline")
        m["kv_eff_pct"] = 100 * m["gbs_qwen_32k"] / PEAK_BW
        m["sigma_pct"] = 100 * max(sigs)
        m["combined_score"] = math.exp(sum(
            math.log(m[f"speedup_{t}"]) for t, *_ in PRODUCT_SHAPES)
            / len(PRODUCT_SHAPES))
        return m, ln

    metrics, lines = _measure(BLOCKS)
    best = _best_so_far()
    margin = max(MIN_MARGIN, 2 * metrics["sigma_pct"] / 100)
    if metrics["combined_score"] > best + margin:
        first = metrics["combined_score"]
        defended = []
        for i in range(DEFENSE_BLOCKS):
            m_i, _ = _measure(BLOCKS, gap_s=DEFENSE_GAP_S if i else 0.0)
            defended.append(m_i)
        worst = min(defended, key=lambda m: m["combined_score"])
        metrics, lines = worst, lines
        lines.append(f"champion defense: first {first:.4f}, worst of "
                     f"{DEFENSE_BLOCKS} spaced re-runs "
                     f"{worst['combined_score']:.4f} (best so far {best:.4f})")
    if metrics["combined_score"] > best:
        try:
            with open(BEST_FILE, "w") as f:
                f.write(f"{metrics['combined_score']:.6f}")
        except Exception:  # noqa: BLE001
            pass

    metrics["stage1_ok"] = 1.0
    res = EvaluationResult(metrics=metrics,
                           artifacts={"performance_report": "\n".join(lines)})
    _log_eval(program_path, "timed", res.metrics, res.artifacts)
    return res
