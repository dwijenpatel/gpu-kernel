"""Analyze telemetry/repro.csv against the P0 gate: per-cycle medians
within ±2% of the overall median, per probe.
Run: uv run python -m harness.analyze_repro
"""

import csv
import os
import statistics
from collections import defaultdict

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "telemetry", "repro.csv")


def main() -> None:
    series = defaultdict(list)
    with open(OUT) as f:
        for row in csv.DictReader(f):
            series[row["probe"]].append(float(row["median_ms"]))
    ok = True
    for probe, vals in series.items():
        med = statistics.median(vals)
        devs = [abs(v - med) / med for v in vals]
        worst = max(devs)
        n_bad = sum(d > 0.02 for d in devs)
        gate = "PASS" if worst <= 0.02 else f"FAIL ({n_bad}/{len(vals)} cycles out)"
        ok &= worst <= 0.02
        print(f"{probe:<12} n={len(vals):>3}  median={med:.3f}ms  "
              f"worst_dev={worst*100:.2f}%  gate(±2%): {gate}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
