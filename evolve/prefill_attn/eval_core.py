"""Campaign #3 eval core: prefill attention at hd=256 vs mx.fast.sdpa.

Contract (see initial_program.py): attention(q, k, v, scale, causal) -> out
  q: (1, H, M, hd) fp16;  k, v: (1, KVH, L, hd) fp16 (GQA, H % KVH == 0)
  out: (1, H, M, hd) fp16 == softmax(q@k^T * scale [causal-masked]) @ v,
  fp32-accurate. With M < L and causal=True, q occupies the LAST M
  positions of the length-L sequence. M and L are ARBITRARY; holdouts are
  deliberately ragged. Bit-deterministic across calls.

Fitness = geomean speedup over the three SEARCH shapes, CAUSAL ONLY.
Prefill in a decoder is always causal; the unmasked mode is measured and
reported (metrics + artifacts) but does not enter the score, because
optimising a mode production never runs is how a campaign wins the wrong
game. Correctness is required in BOTH modes on all shapes regardless.

Reference outputs are CACHED to disk (.ref_cache/). The fp32 explicit
reference materialises a 4 GiB score tensor at the main shape; computing
it once per candidate would dominate eval cost and hammer memory. Inputs
are regenerated deterministically per shape, so the cache is stable
across candidates and sessions; delete the directory to force a rebuild.

Timing is paired: baseline and candidate alternate within each block, so
clock/thermal drift cancels in the ratio. Per-call cost here is 100 to
300 ms, so single-call timing is valid (the dependent-chain rule exists
for microsecond ops where dispatch overlap hides latency; at this
granularity dispatch is noise). Champion defense: a candidate beating
the best-so-far by more than max(2 sigma, 1%) is re-measured in 3 spaced
blocks and the WORST re-run is the score (winner's curse defense,
METHODOLOGY section 5).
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

_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(_DIR))
import sys  # noqa: E402
sys.path.insert(0, REPO)

from harness.attn_check import reference  # noqa: E402

PEAK_T16 = 15.4                 # fp16 NA ceiling, this machine (measured)
REF_CACHE = os.path.join(_DIR, ".ref_cache")
TELEMETRY = os.path.join(REPO, "telemetry", "evolve.jsonl")
BEST_FILE = os.path.join(REPO, "telemetry", ".prefill_attn_best")

# (tag, H, KVH, hd, M, L) — visible to the search, timed.
SEARCH_SHAPES = [
    ("qwen_32k", 16, 2, 256, 2048, 32768),   # the motivating case
    ("qwen_8k", 16, 2, 256, 512, 8192),
    ("gqa8_16k", 32, 4, 256, 1024, 16384),
]
# Correctness-only; NEVER in prompts. Ragged on purpose.
HOLDOUT_SHAPES = [
    ("h_ragged", 16, 2, 256, 1000, 9999),
    ("h_tinyM", 16, 2, 256, 33, 4097),
    ("h_gqa4", 12, 3, 256, 777, 12345),
    ("h_hd192", 16, 2, 192, 1024, 8192),     # a width with no fused kernel
]
# stage1 gate: fast, small, not a prompt shape.
TINY_SHAPES = [("tiny", 8, 2, 256, 64, 1024)]

BLOCKS = 5
DEFENSE_BLOCKS = 3
DEFENSE_GAP_S = 15.0
MIN_MARGIN = 0.01
RTOL, ATOL = 2e-2, 3e-3

FAIL0 = {"combined_score": 0.0, "stage1_ok": 0.0, "na_tf_pct": 0.0}


def _seed_for(shape):
    return int(hashlib.sha256(repr(shape).encode()).hexdigest()[:8], 16)


def _inputs(shape):
    _, H, KVH, hd, M, L = shape
    rng = np.random.default_rng(_seed_for(shape))
    mk = lambda s: mx.array(rng.standard_normal(s, dtype=np.float32)  # noqa: E731
                            ).astype(mx.float16)
    q = mk((1, H, M, hd))
    k = mk((1, KVH, L, hd))
    v = mk((1, KVH, L, hd))
    mx.eval(q, k, v)
    return q, k, v, float(hd) ** -0.5


def _ref(shape, causal, q, k, v, scale):
    """fp32 reference output for (shape, causal), disk-cached."""
    os.makedirs(REF_CACHE, exist_ok=True)
    path = os.path.join(REF_CACHE, f"{shape[0]}_c{int(causal)}.npy")
    if os.path.exists(path):
        return np.load(path)
    want = reference(q, k, v, scale, causal)
    mx.eval(want)
    w = np.array(want, copy=True)
    np.save(path, w)
    del want
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    return w


def _baseline(q, k, v, scale, causal):
    return mx.fast.scaled_dot_product_attention(
        q, k, v, scale=scale, mask="causal" if causal else None)


def _load(program_path):
    spec = importlib.util.spec_from_file_location("candidate", program_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "attention"):
        raise AttributeError("program defines no attention(q,k,v,scale,causal)")
    return mod.attention


def _check_shape(fn, shape, causal):
    """None if correct+deterministic, else a failure string."""
    q, k, v, scale = _inputs(shape)
    lbl = f"{shape[0]} causal={causal}"
    try:
        got = fn(q, k, v, scale, causal)
        mx.eval(got)
    except Exception as e:  # noqa: BLE001
        return f"{lbl}: raised {type(e).__name__}: {str(e)[:300]}"
    g = np.array(got, copy=False)
    want = _ref(shape, causal, q, k, v, scale)
    if g.shape != want.shape:
        return f"{lbl}: shape {g.shape} != {want.shape}"
    if not np.isfinite(g).all():
        return f"{lbl}: NaN/Inf in output"
    if not np.allclose(g, want, rtol=RTOL, atol=ATOL):
        bad = float(np.max(np.abs(g.astype(np.float32)
                                  - want.astype(np.float32))))
        n_bad = int((np.abs(g.astype(np.float32) - want.astype(np.float32))
                     > 0.05).sum())
        return (f"{lbl}: WRONG, max_abs_err={bad:.3e}, "
                f"{n_bad} elements off by >0.05"
                + (" (output is all zeros — the kernel likely compiled to"
                   " a no-op)" if not g.any() else ""))
    again = fn(q, k, v, scale, causal)
    mx.eval(again)
    if not np.array_equal(g, np.array(again, copy=False)):
        return f"{lbl}: nondeterministic across two identical calls"
    del q, k, v, got, again
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    return None


def _time_once(fn, q, k, v, scale, causal):
    mx.synchronize()
    t0 = time.perf_counter()
    mx.eval(fn(q, k, v, scale, causal))
    mx.synchronize()
    return time.perf_counter() - t0


def _paired_speedup(fn, shape, causal, blocks=BLOCKS):
    """Median of per-block baseline/candidate ratios + spread sigma."""
    q, k, v, scale = _inputs(shape)
    for f in (_baseline, fn):                    # warmup: first call compiles
        mx.eval(f(q, k, v, scale, causal))
        mx.eval(f(q, k, v, scale, causal))
    ratios, tcs = [], []
    for _ in range(blocks):
        tb = _time_once(_baseline, q, k, v, scale, causal)
        tc = _time_once(fn, q, k, v, scale, causal)
        ratios.append(tb / tc)
        tcs.append(tc)
    med = statistics.median(ratios)
    sig = (statistics.stdev(ratios) / med if len(ratios) > 1 else 0.0)
    _, H, KVH, hd, M, L = shape
    frac = (L - M / 2) / L if causal else 1.0
    tf = 2 * 2 * H * M * L * hd * frac / statistics.median(tcs) / 1e12
    del q, k, v
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    return med, sig, tf


def _log(program_path, stage, metrics, detail):
    try:
        code = open(program_path).read()
        with open(TELEMETRY, "a") as f:
            f.write(json.dumps(dict(
                ts=time.strftime("%Y-%m-%dT%H:%M:%S"),
                campaign="prefill_attn", stage=stage,
                code_sha=hashlib.sha256(code.encode()).hexdigest()[:12],
                code_chars=len(code), metrics=metrics,
                detail=detail)) + "\n")
    except Exception:  # noqa: BLE001
        pass


def evaluate_stage1(program_path):
    """Cheap kill: compile + correctness on tiny shapes, both modes."""
    try:
        fn = _load(program_path)
    except Exception:  # noqa: BLE001
        art = {"load_failure": traceback.format_exc()[-1200:]}
        _log(program_path, "stage1", dict(FAIL0), art)
        return EvaluationResult(metrics=dict(FAIL0), artifacts=art)
    for shape in TINY_SHAPES + SEARCH_SHAPES[1:2]:
        for causal in (True, False):
            err = _check_shape(fn, shape, causal)
            if err:
                art = {"correctness_failure": err}
                _log(program_path, "stage1", dict(FAIL0), art)
                return EvaluationResult(metrics=dict(FAIL0), artifacts=art)
    m = {"combined_score": 0.5, "stage1_ok": 1.0, "na_tf_pct": 0.0}
    _log(program_path, "stage1", m, {})
    return EvaluationResult(metrics=m, artifacts={})


def evaluate(program_path):
    try:
        fn = _load(program_path)
    except Exception:  # noqa: BLE001
        art = {"load_failure": traceback.format_exc()[-1200:]}
        _log(program_path, "full", dict(FAIL0), art)
        return EvaluationResult(metrics=dict(FAIL0), artifacts=art)

    # Correctness on everything, both modes, before any timing. A fast
    # wrong kernel scores nothing — including the all-zeros no-op this
    # project has already met once (METHODOLOGY failure mode 8).
    for shape in TINY_SHAPES + SEARCH_SHAPES + HOLDOUT_SHAPES:
        for causal in (True, False):
            err = _check_shape(fn, shape, causal)
            if err:
                art = {"correctness_failure": err}
                _log(program_path, "full", dict(FAIL0), art)
                return EvaluationResult(metrics=dict(FAIL0), artifacts=art)

    per, info = {}, {}
    for shape in SEARCH_SHAPES:
        sp, sig, tf = _paired_speedup(fn, shape, causal=True)
        per[shape[0]] = (sp, sig, tf)
        spn, _, _ = _paired_speedup(fn, shape, causal=False, blocks=3)
        info[f"{shape[0]}_nomask"] = round(spn, 4)

    score = math.exp(sum(math.log(max(s, 1e-6)) for s, _, _ in per.values())
                     / len(per))
    sig_max = max(s for _, s, _ in per.values())
    na_pct = 100.0 * per["qwen_32k"][2] / PEAK_T16

    # Champion defense: worst of 3 spaced re-measurements replaces a
    # single lucky reading before it can become the new best.
    try:
        best = float(open(BEST_FILE).read().strip())
    except Exception:  # noqa: BLE001
        best = 1.0
    defended = False
    if score > best + max(2 * sig_max * score, MIN_MARGIN):
        worst = score
        for _ in range(DEFENSE_BLOCKS):
            time.sleep(DEFENSE_GAP_S)
            r = [_paired_speedup(fn, s, True, blocks=3)[0]
                 for s in SEARCH_SHAPES]
            worst = min(worst, math.exp(sum(math.log(max(x, 1e-6))
                                            for x in r) / len(r)))
        score, defended = worst, True
        if score > best:
            try:
                with open(BEST_FILE, "w") as f:
                    f.write(f"{score:.6f}")
            except Exception:  # noqa: BLE001
                pass

    metrics = {
        "combined_score": round(score, 4),
        "stage1_ok": 1.0,
        "na_tf_pct": round(na_pct, 2),
        **{f"speedup_{t}": round(s, 4) for t, (s, _, _) in per.items()},
        **{f"sigma_{t}": round(g, 4) for t, (_, g, _) in per.items()},
        **info,
    }
    artifacts = {
        "summary": " | ".join(
            f"{t}: {s:.3f}x (sigma {g:.1%}, {tf:.2f} TF causal)"
            for t, (s, g, tf) in per.items())
        + f" | nomask: {info}"
        + (" | DEFENDED (worst of 3 spaced re-runs)" if defended else ""),
    }
    _log(program_path, "full", metrics, {"defended": defended})
    return EvaluationResult(metrics=metrics, artifacts=artifacts)
