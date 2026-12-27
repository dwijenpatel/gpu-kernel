"""Audit v2 overnight sweep: dependent-chain op suite x3 rounds +
llama.cpp E2E cross-check. Appends telemetry/audit2.csv.

Night:  uv run python -m audit.run_night2
Smoke:  uv run python -m audit.run_night2 --smoke
"""

import argparse
import csv
import os
import time

from audit import chain_audit, llamabench

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "telemetry", "audit2.csv")


def main():
    from harness.nax_check import require_nax
    require_nax()
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--gap-min", type=float, default=45.0)
    args = ap.parse_args()
    smoke = args.smoke
    rounds = args.rounds or (1 if smoke else 3)

    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["ts", "section", "round", "model", "probe", "value",
                        "unit", "pct_roofline", "sigma_rel"])

        def w_row(section, rnd, model, probe, value, unit, pct, sig=0.0):
            w.writerow([time.strftime("%Y-%m-%dT%H:%M:%S"), section, rnd,
                        model, probe, f"{value:.4f}", unit, f"{pct:.2f}",
                        f"{sig:.4f}"])
            fh.flush()

        if not smoke:
            print("burn-in...")
            chain_audit.run(smoke=True)

        for i in range(1, rounds + 1):
            print(f"chain audit round {i}/{rounds} {time.strftime('%H:%M:%S')}")
            for r in chain_audit.run(smoke=smoke):
                w_row("chain", str(i), r["model"], r["probe"], r["value"],
                      r["unit"], r["pct"], r["sigma"])
            if i < rounds:
                time.sleep(args.gap_min * 60)

        print("llama-bench E2E...")
        for r in llamabench.run(smoke=smoke):
            w_row("e2e", "1", r["tag"], r["probe"], r["value"],
                  r["unit"], r["pct"])
    print(f"done -> {OUT}")


if __name__ == "__main__":
    main()
