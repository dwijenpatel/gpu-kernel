"""harness.sustained with the campaign-#3 prefill champion patched in.

Exists for the chunk-size ladder: the champion removed the unfused
fallback's score-matrix transient (measured peak DROPPED 0.5 GiB at
32k/512), which may unblock the prefill_step raise that was fatally
unrunnable on stock attention (2026-07-26 watchdog panic). Every rung
this records in telemetry/sustained.jsonl extends membudget's
measured-peak database, so the gate learns as the ladder climbs.

All sustained.py flags pass through, including --force — which is only
ever used attended, one rung at a time, vitals checked between rungs.

    PYTHONPATH=. <venv-python> evolve/e2e/sustained_patched.py \
        --ctx 8192 --prefill-step 512 1024 2048 --gen 40
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

import evolve.e2e.patch_mlx_lm as patch
from harness import sustained


def main():
    patch.apply(moe=False, sdpa=True, decode=False, prefill=True)
    sustained.main()
    calls = patch.CALLS["prefill"]
    print(f"[patch  ] prefill hook calls: {calls}", flush=True)
    if calls == 0:
        print("[patch  ] WARNING: champion never invoked — these rows "
              "measured STOCK attention. Do not attribute them.",
              flush=True)


if __name__ == "__main__":
    main()
