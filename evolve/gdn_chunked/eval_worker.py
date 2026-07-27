"""Subprocess shim: run one evaluation stage in an isolated process.

Why: measured 2026-07-23 — a volatile-spin Metal kernel blocks mx.eval
FOREVER on this machine (no OS GPU watchdog kill within 240s), and a
blocked C++ thread cannot be cancelled from Python. Isolation must be
process-level: the parent SIGKILLs this worker on timeout; the GPU and
other processes (llama-server) survive the orphaned command buffer.

Usage: python eval_worker.py <stage1|full> <program_path>
Prints one JSON object {metrics: {...}, artifacts: {...}} to stdout.
"""

import json
import sys


def main():
    stage, path = sys.argv[1], sys.argv[2]
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    import eval_core
    fn = eval_core.evaluate_stage1 if stage == "stage1" else eval_core.evaluate
    res = fn(path)
    print(json.dumps({"metrics": res.metrics,
                      "artifacts": {k: str(v) for k, v in
                                    (res.artifacts or {}).items()}}))


if __name__ == "__main__":
    main()
