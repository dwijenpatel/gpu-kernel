"""Tonight's full sweep: Phase 2 audit + census polish.

Night:  uv run python -m audit.run_night
Smoke:  uv run python -m audit.run_night --smoke

Order: MLX op audit x3 rounds (interleaved across the night) ->
llama-bench E2E (loads models; needs no server running) -> SLC fine
sweep -> 20min throttle curve. Appends telemetry/audit.csv.
"""

import argparse
import csv
import os
import time

from audit import llamabench, mlx_audit
from census import slc_sweep, throttle

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "telemetry", "audit.csv")


def w_row(w, f, section, rnd, model, probe, value, unit, pct, iqr=0.0):
    w.writerow([time.strftime("%Y-%m-%dT%H:%M:%S"), section, rnd, model,
                probe, f"{value:.4f}", unit, f"{pct:.2f}", f"{iqr:.4f}"])
    f.flush()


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
                        "unit", "pct_roofline", "iqr_rel"])
        # burn-in (discarded by analysis per Phase-0 rule)
        if not smoke:
            print("burn-in...")
            mlx_audit.run(smoke=True)

        for i in range(1, rounds + 1):
            print(f"mlx audit round {i}/{rounds} {time.strftime('%H:%M:%S')}")
            for r in mlx_audit.run(smoke=smoke):
                w_row(w, fh, "mlx", str(i), r["model"], r["probe"],
                      r["value"], r["unit"], r["pct"], r["iqr"])
            if i < rounds:
                time.sleep(args.gap_min * 60)

        print("llama-bench E2E...")
        for r in llamabench.run(smoke=smoke):
            w_row(w, fh, "e2e", "1", r["tag"], r["probe"], r["value"],
                  r["unit"], r["pct"])

        print("SLC sweep...")
        for r in slc_sweep.run(smoke=smoke):
            w_row(w, fh, "slc", "1", "-", r["probe"], r["gbs"], "GB/s", 0.0,
                  r["iqr_rel"])

        print("throttle curve...")
        for r in throttle.run(minutes=1.0 if smoke else 20.0,
                              window_s=10.0 if smoke else 30.0):
            w_row(w, fh, "throttle", "1", "-", f"t{r['t_min']}", r["gbs"],
                  "GB/s", 0.0)
    print(f"done -> {OUT}")


if __name__ == "__main__":
    main()
