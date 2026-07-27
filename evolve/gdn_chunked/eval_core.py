"""Campaign #4 eval core: chunked gated-delta vs the sequential kernel.

Contract (see initial_program.py): gdn_chunk(q,k,v,g,beta,state) ->
(y, state_out). BOTH outputs are gated — a candidate that nails y but
corrupts the carry state poisons every later chunk in serving, which is
worse than being wrong loudly.

REFERENCE is the shipping sequential kernel (fp32 state,
bit-deterministic, itself validated against the fp32 ops loop by
mlx-lm's own tests and spot-checked here at import). A chunked
formulation reorders the arithmetic, so equality is toleranced;
tolerance is CALIBRATED, not invented: the fp32 ops loop vs the kernel
at T=256 measures the reorder-free noise floor, and candidates get 5x
that plus a relative-L2 gate of 1%. State-carry correctness is checked
by running TWO consecutive chunks and comparing against one double-
length reference call — the exact composition serving performs.

Fitness = geomean speedup over T=512/1024/2048 at the model's real
dims (Hk16/Hv32/Dk=Dv=128), nonzero carry-in state, timed in dependent
chains (state_out feeds the next call's state, which is what serving
does and what defeats pipelining that serving cannot have).
"""

import hashlib
import importlib.util
import json
import math
import os
import statistics
import sys
import time
import traceback

import mlx.core as mx
import numpy as np

from openevolve.evaluation_result import EvaluationResult

_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(_DIR))
sys.path.insert(0, REPO)

from mlx_lm.models.gated_delta import gated_delta_kernel, gated_delta_ops  # noqa: E402

TELEMETRY = os.path.join(REPO, "telemetry", "evolve.jsonl")
BEST_FILE = os.path.join(REPO, "telemetry", ".gdn_chunked_best")

HK, HV, DK, DV = 16, 32, 128, 128            # qwen3.6-35b GDN dims
# (tag, T) — timed. T=1024 is the serving chunk after the 2026-07-27 ladder.
SEARCH_TS = [("t512", 512), ("t1024", 1024), ("t2048", 2048)]
# correctness-only; ragged + tiny + carry-composition. Never in prompts.
HOLDOUT_TS = [("h_ragged", 1000), ("h_tiny", 33), ("h_odd", 777)]

BLOCKS = 5
STRIP = 8
DEFENSE_BLOCKS = 3
DEFENSE_GAP_S = 15.0
MIN_MARGIN = 0.01
REL_L2_MAX = 0.005

FAIL0 = {"combined_score": 0.0, "stage1_ok": 0.0, "t1024_x": 0.0}

_CAL = {}


def _inputs(T, seed, zero_state=False):
    """Inputs must reproduce the CALLER's normalization, not just its
    shapes. qwen3_5.py feeds q = inv_scale^2 * rms_norm(q) and
    k = inv_scale * rms_norm(k), so |k| = 1 per row — which is what makes
    the delta rule stable (beta*|k|^2 < 2). Raw gaussian k has
    beta*|k|^2 ~ 16 and the recurrence EXPLODES: the first draft of this
    file did exactly that and its own reference went NaN. Same class of
    bug as the 2026-07-26 bf16 incident: shape-correct, contract-wrong.
    """
    rng = np.random.default_rng(seed)
    inv = float(DK) ** -0.5
    raw = lambda *s: mx.array(rng.standard_normal(s, dtype=np.float32)  # noqa: E731
                              ).astype(mx.bfloat16)
    q = (inv * inv * mx.fast.rms_norm(raw(1, T, HK, DK), None, 1e-6)
         ).astype(mx.bfloat16)
    k = (inv * mx.fast.rms_norm(raw(1, T, HK, DK), None, 1e-6)
         ).astype(mx.bfloat16)
    v = (raw(1, T, HV, DV) * 0.5).astype(mx.bfloat16)
    beta = mx.sigmoid(raw(1, T, HV))
    # g in (0,1) with realistic spread (real gates: exp(-exp(A)*softplus))
    g = mx.array(np.exp(-np.abs(rng.standard_normal((1, T, HV))) * 0.5
                        ).astype(np.float32))
    if zero_state:
        st = mx.zeros((1, HV, DV, DK), dtype=mx.float32)
    else:
        # real carry states are bounded (the recurrence is contractive on
        # unit-norm k); ~N(0, 0.3) matches observed magnitudes
        st = mx.array((0.3 * rng.standard_normal((1, HV, DV, DK))
                       ).astype(np.float32))
    mx.eval(q, k, v, beta, g, st)
    return q, k, v, g, beta, st


def _ref(q, k, v, g, beta, st):
    y, s = gated_delta_kernel(q, k, v, g, beta, st, None)
    mx.eval(y, s)
    return y, s


def _calibrate():
    """Noise floor: fp32 ops loop vs the kernel at T=256."""
    if "tol" in _CAL:
        return _CAL["tol"]
    q, k, v, g, beta, st = _inputs(256, seed=1234)
    yk, sk = _ref(q, k, v, g, beta, st)
    yo, so = gated_delta_ops(q, k, v, g, beta, st, None)
    mx.eval(yo, so)
    ey = float(mx.max(mx.abs(yk.astype(mx.float32) - yo.astype(mx.float32))).item())
    es = float(mx.max(mx.abs(sk - so)).item())
    _CAL["tol"] = (max(5 * ey, 2e-2), max(5 * es, 2e-2))
    return _CAL["tol"]


def _load(program_path):
    spec = importlib.util.spec_from_file_location("candidate", program_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "gdn_chunk"):
        raise AttributeError("program defines no gdn_chunk(q,k,v,g,beta,state)")
    return mod.gdn_chunk


def _check(fn, T, seed, zero_state=False):
    tol_y, tol_s = _calibrate()
    q, k, v, g, beta, st = _inputs(T, seed, zero_state)
    lbl = f"T={T} zero_state={zero_state}"
    try:
        y, s = fn(q, k, v, g, beta, st)
        mx.eval(y, s)
    except Exception as e:  # noqa: BLE001
        return f"{lbl}: raised {type(e).__name__}: {str(e)[:300]}"
    ry, rs = _ref(q, k, v, g, beta, st)
    yf = y.astype(mx.float32)
    ryf = ry.astype(mx.float32)
    if y.shape != ry.shape or s.shape != rs.shape:
        return f"{lbl}: shape mismatch y{y.shape} s{s.shape}"
    if not (mx.isfinite(yf).all().item() and mx.isfinite(s).all().item()):
        return f"{lbl}: NaN/Inf"
    ey = float(mx.max(mx.abs(yf - ryf)).item())
    es = float(mx.max(mx.abs(s.astype(mx.float32) - rs)).item())
    l2 = float((mx.sum((yf - ryf) ** 2) ** 0.5
                / (mx.sum(ryf ** 2) ** 0.5 + 1e-9)).item())
    # relative-L2 on the STATE as well: max-abs cannot see a small
    # multiplicative drift (state * 0.999 sailed under the absolute
    # tolerance in this file's own smoke), and state drift compounds
    # across every later chunk in serving
    l2s = float((mx.sum((s.astype(mx.float32) - rs) ** 2) ** 0.5
                 / (mx.sum(rs ** 2) ** 0.5 + 1e-9)).item())
    if ey > tol_y or es > tol_s or l2 > REL_L2_MAX or l2s > REL_L2_MAX:
        zero = " (y is all zeros — kernel may have compiled to a no-op)" \
            if not bool(mx.any(yf != 0).item()) else ""
        return (f"{lbl}: WRONG y_err={ey:.3e} (tol {tol_y:.1e}) "
                f"state_err={es:.3e} (tol {tol_s:.1e}) relL2_y={l2:.4f} "
                f"relL2_state={l2s:.4f}{zero}")
    y2, s2 = fn(q, k, v, g, beta, st)
    mx.eval(y2, s2)
    if not (mx.array_equal(y, y2).item() and mx.array_equal(s, s2).item()):
        return f"{lbl}: nondeterministic across identical calls"
    return None


def _check_carry(fn, T, seed):
    """Two consecutive chunks must equal one double-length reference."""
    tol_y, tol_s = _calibrate()
    q, k, v, g, beta, st = _inputs(2 * T, seed)
    ry, rs = _ref(q, k, v, g, beta, st)
    try:
        y1, s1 = fn(q[:, :T], k[:, :T], v[:, :T], g[:, :T], beta[:, :T], st)
        mx.eval(y1, s1)
        y2, s2 = fn(q[:, T:], k[:, T:], v[:, T:], g[:, T:], beta[:, T:], s1)
        mx.eval(y2, s2)
    except Exception as e:  # noqa: BLE001
        return f"carry T={T}: raised {type(e).__name__}: {str(e)[:300]}"
    ey = float(mx.max(mx.abs(mx.concatenate([y1, y2], axis=1).astype(mx.float32)
                             - ry.astype(mx.float32))).item())
    es = float(mx.max(mx.abs(s2.astype(mx.float32) - rs)).item())
    if ey > 2 * tol_y or es > 2 * tol_s:
        return (f"carry T={T}: split-vs-whole mismatch y_err={ey:.3e} "
                f"state_err={es:.3e} — the carry state is wrong, which "
                f"silently poisons every later chunk in serving")
    return None


def _time_chain(fn, T, seed):
    """Dependent chain: each call's state_out feeds the next call."""
    q, k, v, g, beta, st = _inputs(T, seed)

    def strip():
        s = st
        for _ in range(STRIP):
            y, s = fn(q, k, v, g, beta, s)
        mx.eval(y, s)
    strip()                                   # warmup/compile
    mx.synchronize()
    ts = []
    for _ in range(BLOCKS):
        mx.synchronize()
        t0 = time.perf_counter()
        strip()
        mx.synchronize()
        ts.append((time.perf_counter() - t0) / STRIP)
    med = statistics.median(ts)
    sig = statistics.stdev(ts) / med if len(ts) > 1 else 0.0
    return med, sig


def _speedups(fn):
    per = {}
    for tag, T in SEARCH_TS:
        tb, _ = _time_chain(lambda *a: gated_delta_kernel(*a, None), T, seed=7)
        tc, sig = _time_chain(fn, T, seed=7)
        per[tag] = (tb / tc, sig)
    return per


def _log(program_path, stage, metrics, detail):
    try:
        code = open(program_path).read()
        with open(TELEMETRY, "a") as f:
            f.write(json.dumps(dict(
                ts=time.strftime("%Y-%m-%dT%H:%M:%S"),
                campaign="gdn_chunked", stage=stage,
                code_sha=hashlib.sha256(code.encode()).hexdigest()[:12],
                code_chars=len(code), metrics=metrics,
                detail=detail)) + "\n")
    except Exception:  # noqa: BLE001
        pass


def evaluate_stage1(program_path):
    try:
        fn = _load(program_path)
    except Exception:  # noqa: BLE001
        art = {"load_failure": traceback.format_exc()[-1200:]}
        _log(program_path, "stage1", dict(FAIL0), art)
        return EvaluationResult(metrics=dict(FAIL0), artifacts=art)
    for T, zs in ((64, True), (256, False)):
        err = _check(fn, T, seed=11, zero_state=zs)
        if err:
            art = {"correctness_failure": err}
            _log(program_path, "stage1", dict(FAIL0), art)
            return EvaluationResult(metrics=dict(FAIL0), artifacts=art)
    m = {"combined_score": 0.5, "stage1_ok": 1.0, "t1024_x": 0.0}
    _log(program_path, "stage1", m, {})
    return EvaluationResult(metrics=m, artifacts={})


def evaluate(program_path):
    try:
        fn = _load(program_path)
    except Exception:  # noqa: BLE001
        art = {"load_failure": traceback.format_exc()[-1200:]}
        _log(program_path, "full", dict(FAIL0), art)
        return EvaluationResult(metrics=dict(FAIL0), artifacts=art)

    for tag, T in SEARCH_TS + HOLDOUT_TS:
        for zs in (False, True):
            err = _check(fn, T, seed=13, zero_state=zs)
            if err:
                art = {"correctness_failure": err}
                _log(program_path, "full", dict(FAIL0), art)
                return EvaluationResult(metrics=dict(FAIL0), artifacts=art)
    err = _check_carry(fn, 512, seed=17)
    if err:
        art = {"correctness_failure": err}
        _log(program_path, "full", dict(FAIL0), art)
        return EvaluationResult(metrics=dict(FAIL0), artifacts=art)

    per = _speedups(fn)
    score = math.exp(sum(math.log(max(x, 1e-6)) for x, _ in per.values())
                     / len(per))
    sig_max = max(s for _, s in per.values())

    try:
        best = float(open(BEST_FILE).read().strip())
    except Exception:  # noqa: BLE001
        best = 1.0
    defended = False
    if score > best + max(2 * sig_max * score, MIN_MARGIN):
        worst = score
        for _ in range(DEFENSE_BLOCKS):
            time.sleep(DEFENSE_GAP_S)
            p = _speedups(fn)
            worst = min(worst, math.exp(sum(math.log(max(x, 1e-6))
                                            for x, _ in p.values()) / len(p)))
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
        "t1024_x": round(per["t1024"][0], 4),
        **{f"speedup_{t}": round(x, 4) for t, (x, _) in per.items()},
        **{f"sigma_{t}": round(s, 4) for t, (_, s) in per.items()},
    }
    artifacts = {"summary": " | ".join(
        f"{t}: {x:.3f}x (sigma {s:.1%})" for t, (x, s) in per.items())
        + (" | DEFENDED" if defended else "")}
    _log(program_path, "full", metrics, {"defended": defended})
    return EvaluationResult(metrics=metrics, artifacts=artifacts)
