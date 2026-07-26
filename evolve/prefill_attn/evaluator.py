"""OpenEvolve evaluator for campaign #3 (process isolation + safety).

Same three layers as campaign #2 (see that evaluator and
project/gpu-hang-incident.md), with ONE deliberate difference:

**threadgroup_barrier is ALLOWED in this campaign.** The NA-path flash
kernel is impossible without it — scores must be staged in threadgroup
memory between the two matmul2d ops, and that handoff is a barrier by
definition. The seed uses six per tile and beats the fallback 1.3x.

What replaces the ban, in order of what actually protects the machine:
1. The subprocess hang cap (240s, SIGKILL) — a deadlocked barrier wedges
   ONE killable worker process, not the parent.
2. The dead-man switch — first hang disables all further GPU work until
   a human clears it.
3. Prompt-level rules — barriers must be threadgroup-uniform: never
   under a condition that varies within the threadgroup, never after a
   divergent return/break. The mutator is told this is the one mistake
   that hangs rather than fails.
4. This campaign LAUNCHES ATTENDED (operator decision, 2026-07-26):
   barrier deadlock risk is why it was queued for a supervised session.

The rest of the static screen stands: a hung kernel still freezes this
machine if it escapes the subprocess (firmware lockup detection takes
minutes, SIGKILL does not reclaim a command buffer), so unbounded-loop
constructs remain rejected before any GPU work.
"""

import hashlib
import json
import os
import re
import subprocess
import sys
import time

from openevolve.evaluation_result import EvaluationResult

_DIR = os.path.dirname(os.path.abspath(__file__))
HANG_TIMEOUT_S = 240   # full eval ~60-90s measured; < openevolve timeout
KILL_FILE = os.path.join(_DIR, "openevolve_output", "GPU_HANG_STOP")
TELEMETRY = os.path.join(os.path.dirname(os.path.dirname(_DIR)),
                         "telemetry", "evolve.jsonl")

FAIL0 = {"combined_score": 0.0, "stage1_ok": 0.0, "na_tf_pct": 0.0}


def _log_reject(program_path, stage, artifacts):
    try:
        code = open(program_path).read()
        with open(TELEMETRY, "a") as f:
            f.write(json.dumps(dict(
                ts=time.strftime("%Y-%m-%dT%H:%M:%S"), campaign="prefill_attn",
                stage=stage, code_sha=hashlib.sha256(code.encode()).hexdigest()[:12],
                code_chars=len(code), metrics=dict(FAIL0),
                fail={k: str(v)[-400:] for k, v in artifacts.items()})) + "\n")
    except Exception:  # noqa: BLE001 — telemetry never blocks
        pass


# NOTE: no barrier ban (see module docstring). Everything here can make
# a kernel non-terminating regardless of barriers.
BANNED = [
    (re.compile(r"\bwhile\b"), "while loops"),
    (re.compile(r"\bdo\s*\{"), "do/while loops"),
    (re.compile(r"\bgoto\b"), "goto"),
    (re.compile(r"\bvolatile\b"), "volatile"),
    (re.compile(r"for\s*\(\s*;\s*;"), "for(;;) infinite loops"),
]


def _static_screen(program_path):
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
                       f"watchdog). Only shape-bounded `for` loops are "
                       f"allowed; no while/do/goto/volatile. Barriers ARE "
                       f"allowed but must be threadgroup-uniform."})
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
    sys.path.insert(0, os.path.dirname(os.path.dirname(_DIR)))
    from harness.gpulock import gpu_lock
    with gpu_lock(tag=f"{stage}:%s" % os.path.basename(_DIR)):
        try:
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
                           f"work this run. Likeliest cause in this campaign "
                           f"is a non-uniform barrier (a barrier under a "
                           f"tid-dependent condition deadlocks the "
                           f"threadgroup)."})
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
