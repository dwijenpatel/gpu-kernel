"""OpenEvolve evaluator (process-isolation wrapper + machine safety).

Layers (see project/gpu-hang-incident.md for why each exists):
1. STATIC SCREEN before any GPU work: unbounded-loop / barrier
   constructs are rejected outright. On this machine a spinning Metal
   kernel is not recoverable — firmware lockup detection takes
   minutes, SIGKILL does not reclaim the command buffer, and the
   2026-07-23 freeze proved WindowServer dies next. Prevention only.
2. Process isolation: GPU work runs in a SIGKILL-able subprocess
   (eval_worker.py -> eval_core.py) so a hang cannot wedge the
   OpenEvolve worker. This protects the RUN, not the machine.
3. DEAD-MAN SWITCH: if any evaluation hits the hang timeout, a
   kill-file is written and every subsequent candidate fast-fails
   without touching the GPU, until a human removes the file.
"""

import fcntl  # noqa: F401 — kept for back-compat imports
import hashlib
import json
import os
import re
import subprocess
import sys
import time

from openevolve.evaluation_result import EvaluationResult

_DIR = os.path.dirname(os.path.abspath(__file__))
HANG_TIMEOUT_S = 150   # < openevolve evaluator.timeout (180)
KILL_FILE = os.path.join(_DIR, "openevolve_output", "GPU_HANG_STOP")
TELEMETRY = os.path.join(os.path.dirname(os.path.dirname(_DIR)),
                         "telemetry", "evolve.jsonl")

FAIL0 = {"combined_score": 0.0, "stage1_ok": 0.0, "mbu_pct": 0.0}


def _log_reject(program_path, stage, artifacts):
    """Log wrapper-level rejections (screen/dead-man/hang/crash) that
    never reach eval_core's logger — so publication data captures every
    candidate, including safety rejects."""
    try:
        code = open(program_path).read()
        with open(TELEMETRY, "a") as f:
            f.write(json.dumps(dict(
                ts=time.strftime("%Y-%m-%dT%H:%M:%S"), campaign="sdpa_decode",
                stage=stage, code_sha=hashlib.sha256(code.encode()).hexdigest()[:12],
                code_chars=len(code), metrics=dict(FAIL0),
                fail={k: str(v)[-400:] for k, v in artifacts.items()})) + "\n")
    except Exception:  # noqa: BLE001 — telemetry never blocks
        pass

# Constructs that can produce non-terminating or deadlocking GPU code.
# This op class needs only shape-bounded `for` loops; barriers are
# banned until a screen that can check for divergent-flow barriers
# exists. Checked against the WHOLE program file (Python + MSL
# strings) — crude by design; false positives get artifact feedback
# and cost one candidate.
BANNED = [
    (re.compile(r"\bwhile\s*[\(:]"), "while loops"),
    (re.compile(r"\bdo\s*\{"), "do/while loops"),
    (re.compile(r"\bgoto\b"), "goto"),
    (re.compile(r"\bvolatile\b"), "volatile"),
    (re.compile(r"for\s*\(\s*;\s*;"), "for(;;) infinite loops"),
    (re.compile(r"threadgroup_barrier|simdgroup_barrier"), "barriers"),
]


def _static_screen(program_path):
    """Return an EvaluationResult rejection, or None if clean."""
    try:
        src = open(program_path).read()
    except Exception as e:  # noqa: BLE001
        return EvaluationResult(metrics=dict(FAIL0),
                                artifacts={"load_failure": str(e)})
    hits = [label for pat, label in BANNED if pat.search(src)]
    if hits:
        return EvaluationResult(
            metrics=dict(FAIL0),
            artifacts={"static_screen_failure":
                       f"banned construct(s): {', '.join(hits)}. "
                       f"A hung kernel freezes this machine (no GPU "
                       f"watchdog), so only shape-bounded `for` loops "
                       f"are allowed; no while/do/goto/volatile, no "
                       f"threadgroup/simdgroup barriers. Rewrite with "
                       f"bounded for loops and simd_* reductions."})
    return None


def _run(stage, program_path):
    if os.path.exists(KILL_FILE):
        res = EvaluationResult(
            metrics=dict(FAIL0),
            artifacts={"dead_man_switch":
                       "GPU work disabled: a previous candidate hit the "
                       "hang timeout. Human must inspect the machine and "
                       f"remove {KILL_FILE} to resume."})
        _log_reject(program_path, "dead_man", res.artifacts)
        return res
    rejected = _static_screen(program_path)
    if rejected is not None:
        _log_reject(program_path, "screen", rejected.artifacts)
        return rejected
    # Serialize ALL GPU work MACHINE-WIDE (harness.gpulock): the
    # 2026-07-24 IOGPU kernel panic came from two uncoordinated GPU
    # processes; per-campaign locks are not enough.
    import sys as _sys
    _sys.path.insert(0, os.path.dirname(os.path.dirname(_DIR)))
    from harness.gpulock import gpu_lock
    with gpu_lock(tag=f"{stage}:%s" % os.path.basename(_DIR)):
        try:
            # re-check inside the lock: another worker may have engaged
            # the dead-man switch while we waited
            if os.path.exists(KILL_FILE):
                return EvaluationResult(
                    metrics=dict(FAIL0),
                    artifacts={"dead_man_switch": "GPU work disabled "
                               "(engaged while queued for the GPU lock)."})
            p = subprocess.run(
                [sys.executable, os.path.join(_DIR, "eval_worker.py"),
                 stage, program_path],
                capture_output=True, text=True, timeout=HANG_TIMEOUT_S,
                cwd=os.path.dirname(os.path.dirname(_DIR)))
        except subprocess.TimeoutExpired:
            os.makedirs(os.path.dirname(KILL_FILE), exist_ok=True)
            with open(KILL_FILE, "w") as f:
                f.write(f"hang at stage={stage}\nprogram:\n"
                        + open(program_path).read())
            return EvaluationResult(
                metrics=dict(FAIL0),
                artifacts={"hang_failure":
                           f"evaluation exceeded {HANG_TIMEOUT_S}s and was "
                           f"killed. DEAD-MAN SWITCH ENGAGED: no further GPU "
                           f"work this run (a wedged command buffer can "
                           f"freeze the machine)."})
        finally:
            pass
    if p.returncode != 0:
        return EvaluationResult(
            metrics=dict(FAIL0),
            artifacts={"crash_failure":
                       (p.stderr or p.stdout or "no output")[-2000:]})
    try:
        out = json.loads(p.stdout.strip().splitlines()[-1])
        return EvaluationResult(metrics=out["metrics"],
                                artifacts=out.get("artifacts") or {})
    except Exception:  # noqa: BLE001
        return EvaluationResult(
            metrics=dict(FAIL0),
            artifacts={"protocol_failure": p.stdout[-1000:]})


def evaluate_stage1(program_path):
    return _run("stage1", program_path)


def evaluate(program_path):
    return _run("full", program_path)


evaluate_stage2 = evaluate
