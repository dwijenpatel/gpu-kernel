"""OpenEvolve evaluator for the MoE expert-FFN campaign.

Wraps this project's measurement discipline into the OpenEvolve
contract (evaluate_stage1 / evaluate):

- stage1: import + tiny-shape correctness gate (seconds; kills broken
  candidates before real GPU time).
- evaluate: verifier pass (fresh inputs, tolerance vs fp32-dequant
  reference, NaN/Inf, double-run determinism, HOLDOUT shapes the
  search never sees) then paired interleaved A/B timing vs the fixed
  gather_qmm incumbent, order alternating per round so both thermal
  drift and position bias cancel.

candidates define:  prepare(gate, up, down) -> state   [untimed, capped]
                    moe_ffn(x, state, idx, probs) -> (1,1,D) f16 [timed]

combined_score = geometric mean of per-product-shape speedups.
metrics include mbu_pct (custom MAP-Elites feature dimension).
Errors and the per-shape table go back to the LLM via artifacts.

Weight stacks are cached per worker process (values don't affect
timing); x / idx / probs are fresh every evaluation.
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

GROUP, BITS = 64, 4
BPW = 4.5 / 8
PEAK_BW = 120.4  # GB/s, census 2026-07-22
MEM_CAP = 1.35   # state bytes vs quantized-input bytes
PREP_CAP_S = 60.0

# (tag, E, D, F, k) — timed, shown to the search via feedback
PRODUCT_SHAPES = [
    ("qwen35b", 256, 2048, 512, 8),
    ("coder80b", 512, 2048, 512, 10),
]
# correctness-only; never appear in prompts or feedback tables
HOLDOUT_SHAPES = [
    ("h1", 48, 1024, 256, 5),
    ("h2", 64, 320, 192, 3),
]
TINY = ("tiny", 16, 256, 128, 4)

_stacks = {}

TELEMETRY = os.path.join(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))), "telemetry", "evolve.jsonl")


def _log_eval(program_path, stage, metrics, artifacts):
    """One JSONL row per evaluation, success or failure — publication
    raw data (charts of candidate scores over time, failure taxonomy).
    code_sha joins rows to program code in checkpoints/traces."""
    try:
        code = open(program_path).read()
        row = dict(ts=time.strftime("%Y-%m-%dT%H:%M:%S"),
                   campaign="moe_ffn", stage=stage,
                   code_sha=hashlib.sha256(code.encode()).hexdigest()[:12],
                   code_chars=len(code), metrics=metrics,
                   fail={k: str(v)[-400:] for k, v in (artifacts or {}).items()
                         if k.endswith("_failure")} or None)
        with open(TELEMETRY, "a") as f:
            f.write(json.dumps(row) + "\n")
    except Exception:  # noqa: BLE001 — telemetry must never break evolution
        pass


def _stacks_for(E, D, F):
    """gate/up: (E,F,D); down: (E,D,F). Cached per worker process."""
    key = (E, D, F)
    if key not in _stacks:
        def q(shape):
            w = mx.random.normal(shape).astype(mx.float16) * 0.05
            out = mx.quantize(w, group_size=GROUP, bits=BITS)
            mx.eval(out)
            del w
            return out
        _stacks[key] = (q((E, F, D)), q((E, F, D)), q((E, D, F)))
    return _stacks[key]


def _fresh_inputs(rng, E, D, k):
    x = mx.array(rng.standard_normal((1, 1, D), dtype=np.float32)).astype(mx.float16)
    idx = mx.array(rng.choice(E, size=(1, 1, k), replace=False).astype(np.uint32))
    p = rng.random((1, 1, k), dtype=np.float32)
    probs = mx.array(p / p.sum()).astype(mx.float16)
    mx.eval(x, idx, probs)
    return x, idx, probs


def _reference(x, gate, up, down, idx, probs):
    def deq(t):
        return mx.dequantize(*t, group_size=GROUP, bits=BITS).astype(mx.float32)
    G, U, Dn = deq(gate), deq(up), deq(down)
    xf = x.astype(mx.float32).reshape(1, -1)
    pf = np.array(probs.astype(mx.float32)).ravel()
    y = mx.zeros((1, Dn.shape[1]), dtype=mx.float32)
    for j, e in enumerate(np.array(idx).ravel()):
        g = xf @ G[int(e)].T
        u = xf @ U[int(e)].T
        h = g * mx.sigmoid(g) * u
        y = y + float(pf[j]) * (h @ Dn[int(e)].T)
    y = y.reshape(1, 1, -1)
    mx.eval(y)
    return y


def _baseline(x, gate, up, down, idx, probs):
    """MLX's grouped gather_qmm path (mlx-lm switch-MLP style)."""
    xk = mx.expand_dims(x, 2)
    g = mx.gather_qmm(xk, *gate, rhs_indices=idx, transpose=True,
                      group_size=GROUP, bits=BITS)
    u = mx.gather_qmm(xk, *up, rhs_indices=idx, transpose=True,
                      group_size=GROUP, bits=BITS)
    h = g * mx.sigmoid(g) * u
    y = mx.gather_qmm(h, *down, rhs_indices=idx, transpose=True,
                      group_size=GROUP, bits=BITS)
    w = probs.reshape(1, 1, -1, 1, 1).astype(y.dtype)
    return (y * w).sum(axis=2).squeeze(2)


def _load(program_path):
    spec = importlib.util.spec_from_file_location("candidate", program_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    prep = getattr(mod, "prepare", None)
    fn = getattr(mod, "moe_ffn", None)
    if prep is None or fn is None:
        raise AttributeError("program must define prepare(gate, up, down) "
                             "and moe_ffn(x, state, idx, probs)")
    return prep, fn


def _prepared(prep, E, D, F):
    """Run untimed prepare() under time + memory caps."""
    gate, up, down = _stacks_for(E, D, F)
    in_bytes = sum(a.nbytes for t in (gate, up, down) for a in t)
    mx.synchronize()
    m0 = mx.get_active_memory()
    t0 = time.perf_counter()
    state = prep(gate, up, down)
    mx.eval(state)
    dt = time.perf_counter() - t0
    if dt > PREP_CAP_S:
        raise RuntimeError(f"prepare() took {dt:.1f}s > {PREP_CAP_S}s cap")
    dm = mx.get_active_memory() - m0
    if dm > MEM_CAP * in_bytes:
        raise RuntimeError(
            f"prepare() state uses {dm/1e6:.0f}MB > cap "
            f"{MEM_CAP:.2f}x quantized inputs ({MEM_CAP*in_bytes/1e6:.0f}MB)")
    return state, (gate, up, down)


def _check(prep, fn, tag, E, D, F, k, rng):
    """Correctness + determinism on one shape. Returns None or fail-str."""
    try:
        state, (gate, up, down) = _prepared(prep, E, D, F)
    except Exception as e:  # noqa: BLE001
        return f"{tag}: prepare() failed: {type(e).__name__}: {e}"
    x, idx, probs = _fresh_inputs(rng, E, D, k)
    try:
        got = fn(x, state, idx, probs)
        mx.eval(got)
    except Exception as e:  # noqa: BLE001 — any crash is a failure
        return f"{tag}: raised {type(e).__name__}: {e}"
    ref = _reference(x, gate, up, down, idx, probs)
    g, w = np.array(got.astype(mx.float32)), np.array(ref)
    if g.shape != w.shape:
        return f"{tag}: shape {g.shape} != expected {w.shape}"
    if not np.isfinite(g).all():
        return f"{tag}: NaN/Inf in output"
    # fp16 three-matmul chain vs fp32 reference: scale-aware tolerance
    tol = 2e-2 * max(1.0, float(np.abs(w).max()))
    if float(np.max(np.abs(g - w))) > tol:
        return (f"{tag}: mismatch, max_abs_err="
                f"{float(np.max(np.abs(g - w))):.3e} (tol {tol:.1e})")
    got2 = fn(x, state, idx, probs)
    mx.eval(got2)
    if not np.array_equal(g, np.array(got2.astype(mx.float32))):
        return f"{tag}: nondeterministic across runs"
    return None


ROUNDS = 40           # regular evaluation
DEFENSE_ROUNDS = 120  # champion-defense re-run
NOISE_MARGIN = 0.04
BEST_FILE = os.path.join(os.path.dirname(TELEMETRY), ".moe_ffn_best")


def _best_so_far():
    try:
        return float(open(BEST_FILE).read().strip())
    except Exception:
        return 1.0


def _paired_speedup(prep, fn, E, D, F, k, rng, rounds=ROUNDS, warmup=6):
    """Interleaved paired timing, order alternating per round (cancels
    thermal drift AND position bias). Returns (speedup, cand_gbs)."""
    state, (gate, up, down) = _prepared(prep, E, D, F)
    x, idx, probs = _fresh_inputs(rng, E, D, k)

    def run_cand():
        mx.eval(fn(x, state, idx, probs))

    def run_base():
        mx.eval(_baseline(x, gate, up, down, idx, probs))

    for _ in range(warmup):
        run_cand(), run_base()
    mx.synchronize()
    ratios, cand_times = [], []
    for r in range(rounds):
        first, second = (run_cand, run_base) if r % 2 == 0 else (run_base, run_cand)
        mx.synchronize(); t0 = time.perf_counter()
        first()
        mx.synchronize(); t1 = time.perf_counter()
        second()
        mx.synchronize(); t2 = time.perf_counter()
        tc, tb = (t1 - t0, t2 - t1) if r % 2 == 0 else (t2 - t1, t1 - t0)
        cand_times.append(tc)
        ratios.append(tc / max(tb, 1e-9))
    speedup = 1.0 / statistics.median(ratios)
    gbs = k * 3 * F * D * BPW / statistics.median(cand_times) / 1e9
    return speedup, gbs


def evaluate_stage1(program_path):
    """Fast gate: import + tiny-shape correctness."""
    try:
        prep, fn = _load(program_path)
        fail = _check(prep, fn, *TINY, np.random.default_rng())
        if fail:
            res = EvaluationResult(
                metrics={"combined_score": 0.0, "stage1_ok": 0.0,
                         "mbu_pct": 0.0},
                artifacts={"stage1_failure": fail})
        else:
            res = EvaluationResult(metrics={"combined_score": 1.0,
                                            "stage1_ok": 1.0})
    except Exception:
        res = EvaluationResult(
            metrics={"combined_score": 0.0, "stage1_ok": 0.0,
                     "mbu_pct": 0.0},
            artifacts={"stage1_failure": traceback.format_exc()[-2000:]})
    if res.metrics["stage1_ok"] < 1.0:  # stage2 logs successes
        _log_eval(program_path, "stage1", res.metrics, res.artifacts)
    return res


def evaluate(program_path):
    """Full evaluation: verify (incl. holdouts) then paired A/B timing."""
    try:
        prep, fn = _load(program_path)
    except Exception:
        res = EvaluationResult(
            metrics={"combined_score": 0.0, "mbu_pct": 0.0},
            artifacts={"load_failure": traceback.format_exc()[-2000:]})
        _log_eval(program_path, "load", res.metrics, res.artifacts)
        return res

    rng = np.random.default_rng()
    for tag, E, D, F, k in PRODUCT_SHAPES + HOLDOUT_SHAPES:
        fail = _check(prep, fn, tag, E, D, F, k, rng)
        if fail:
            if (tag, E, D, F, k) in HOLDOUT_SHAPES:  # don't leak holdout dims
                fail = "hidden holdout shape:" + fail.split(":", 1)[1]
            res = EvaluationResult(
                metrics={"combined_score": 0.0, "mbu_pct": 0.0},
                artifacts={"correctness_failure": fail})
            _log_eval(program_path, "verify", res.metrics, res.artifacts)
            return res

    def _measure(rounds):
        m, ln = {}, []
        for tag, E, D, F, k in PRODUCT_SHAPES:
            speedup, gbs = _paired_speedup(prep, fn, E, D, F, k, rng,
                                           rounds=rounds)
            m[f"speedup_{tag}"] = speedup
            m[f"gbs_{tag}"] = gbs
            ln.append(f"{tag} (E={E} D={D} F={F} k={k}): "
                      f"speedup {speedup:.3f}x vs gather_qmm baseline, "
                      f"{gbs:.1f} GB/s = {100 * gbs / PEAK_BW:.1f}% of the "
                      f"{PEAK_BW} GB/s bandwidth roofline")
        m["mbu_pct"] = 100 * m["gbs_qwen35b"] / PEAK_BW
        m["combined_score"] = math.exp(
            sum(math.log(m[f"speedup_{t}"]) for t, *_ in PRODUCT_SHAPES)
            / len(PRODUCT_SHAPES))
        return m, ln

    metrics, lines = _measure(ROUNDS)
    # Champion defense: a would-be new best must reproduce its win in a
    # fresh, longer paired run (kills winner's-curse promotions).
    best = _best_so_far()
    if metrics["combined_score"] > best + NOISE_MARGIN:
        first = metrics["combined_score"]
        metrics, lines = _measure(DEFENSE_ROUNDS)
        lines.append(f"champion defense: first run scored {first:.3f}, "
                     f"defended {metrics['combined_score']:.3f} at "
                     f"{DEFENSE_ROUNDS} rounds (best so far {best:.3f})")
    if metrics["combined_score"] > best:
        try:
            with open(BEST_FILE, "w") as f:
                f.write(f"{metrics['combined_score']:.6f}")
        except Exception:  # noqa: BLE001
            pass
    res = EvaluationResult(
        metrics=metrics,
        artifacts={"performance_report": "\n".join(lines)})
    _log_eval(program_path, "timed", res.metrics, res.artifacts)
    return res


# OpenEvolve cascade contract: stage names, not bare `evaluate`.
evaluate_stage2 = evaluate
