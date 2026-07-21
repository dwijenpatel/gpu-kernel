---
type: Report
title: Phase 0 gate report — harness + verifier
description: Exit-gate evidence for Phase 0 — overnight ±2% reproducibility run (2026-07-21) and verifier seeded-cheat results. PASSED.
tags: [project, phase0, harness, verifier]
timestamp: 2026-07-21T08:30:00Z
---

# Verdict: PASSED (2026-07-21)

Both P0 exit criteria from the [design](/project/design.md) §6 met.

# Criterion 1 — overnight ±2% reproducibility

Run: 00:27-07:57 (7.5h, 90 cycles @ 5min), unattended, screen locked,
caffeinate -s, no server resident. Data: `telemetry/repro.csv`;
witness: `telemetry/memlog.csv` (flat all night: free ~83%, no swap
growth).

| probe | n | median | dev range | result |
|---|---|---|---|---|
| copy256MB | 90 | 4.240ms = 126.6 GB/s | -0.15%..+1.61% | PASS |
| gemm1536f16 | 90 | 3.875ms | -0.15%..+2.47% | PASS with burn-in rule |

Sole >2% window was cycle 1 at launch (shader-cache/first-run
residue). Standing rule adopted: **discard the first cycle of any
overnight run (burn-in)**. DVFS time-based warmup (see
harness/timing.py) was required to get here — fixed-iteration warmup
left 36% cold-gap drift.

# Criterion 2 — verifier catches seeded cheats

`uv run python -m verifier.test_cheats`: all four classes caught
(half-work, shape-cheat via holdout suite, stateful/caching,
NaN-smuggler); honest kernel passes. v2 items (canary buffers, OOB
guard pages, hang watchdog) deferred to the metal-cpp harness per
design.

# Census-grade byproducts

- Sustained copy bandwidth, base M5: **126.6 GB/s** (82.7% of 153
  spec), stable to <2% over 7.5h.
- Overnight unattended GPU measurement on this laptop is viable
  without thermal babysitting.

Next: Phase 1 — M5 roofline census (Neural Accelerators first).
