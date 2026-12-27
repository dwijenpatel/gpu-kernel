"""Phase 1 census orchestrator.

Night:  uv run python -m census.run_night            (3 rounds, ~2h apart)
Smoke:  uv run python -m census.run_night --smoke    (1 mini round, ~3min)

Each round runs all suites and appends rows to telemetry/census.csv:
    ts,round,probe,param,value,unit,iqr_rel,llama_up
Round 0 of every run is additionally marked burn_in=1 in the round
column ("0b") per the Phase-0 rule: discard the first cycle.
"""

import argparse
import csv
import os
import subprocess
import time

from census import alu, bandwidth, matmul_ceiling, ssd_probe

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "telemetry", "census.csv")


def llama_up() -> int:
    return subprocess.run(["pgrep", "-xq", "llama-server"]).returncode == 0


def emit(w, f, rnd, probe, param, value, unit, iqr):
    w.writerow([time.strftime("%Y-%m-%dT%H:%M:%S"), rnd, probe, param,
                f"{value:.4f}", unit, f"{iqr:.4f}", llama_up()])
    f.flush()


def one_round(w, f, rnd: str, smoke: bool) -> None:
    ws = 0.3 if smoke else 1.5
    # bandwidth sweep
    sizes = [4, 16, 64] if smoke else [4, 16, 64, 256, 1024, 2048, 3072]
    for s in sizes:
        for r in bandwidth.run(s, iters=8 if smoke else 20, warmup_seconds=ws):
            emit(w, f, rnd, r["probe"], f"{s}MB", r["gbs"], "GB/s", r["iqr_rel"])
    # alu
    for r in alu.run(iters=5 if smoke else 15, warmup_seconds=ws):
        emit(w, f, rnd, r["probe"], "-", r["tflops"], "TFLOPS", r["iqr_rel"])
    # matmul
    msizes = [512, 1024] if smoke else [1024, 2048, 3072, 4096]
    for r in matmul_ceiling.run(msizes, iters=5 if smoke else 12,
                                warmup_seconds=ws):
        if "error" in r:
            emit(w, f, rnd, r["probe"] + "_FAIL", str(r["n"]), 0.0, "-", 0.0)
        else:
            emit(w, f, rnd, r["probe"], str(r["n"]), r["tflops"], "TFLOPS",
                 r["iqr_rel"])
    # ssd
    for r in ssd_probe.run(0.5 if smoke else 4.0,
                           int((0.4 if smoke else 3.0) * 2**30),
                           64 if smoke else 512):
        unit = "ms" if r["probe"].endswith("_ms") else "GB/s"
        emit(w, f, rnd, r["probe"], "-", r["gbs"], unit, 0.0)


def main() -> None:
    from harness.nax_check import require_nax
    require_nax()
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--gap-min", type=float, default=90.0)
    args = ap.parse_args()
    rounds = args.rounds or (1 if args.smoke else 3)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["ts", "round", "probe", "param", "value", "unit",
                        "iqr_rel", "llama_up"])
        # burn-in: one throwaway mini-round (discarded per Phase-0 rule)
        if not args.smoke:
            print("burn-in round (discard)...")
            one_round(w, fh, "0b", smoke=True)
        for i in range(1, rounds + 1):
            print(f"round {i}/{rounds} start {time.strftime('%H:%M:%S')}")
            one_round(w, fh, str(i), smoke=args.smoke)
            if i < rounds:
                time.sleep(args.gap_min * 60 if not args.smoke else 1)
    print(f"census rows appended to {OUT}")


if __name__ == "__main__":
    main()
