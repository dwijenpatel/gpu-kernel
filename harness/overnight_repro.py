"""P0 exit-gate run: overnight reproducibility of the measurement harness.

Every CYCLE_MIN minutes, times two fixed probes (bandwidth-shaped copy,
compute-shaped fp16 matmul) and appends one CSV row per probe. Runs
until END_HOUR local time (default 08:00) or Ctrl-C.

Gate (design §6 P0): window medians within ±2% of the overall median.
Analyze with:  uv run python -m harness.analyze_repro

Run tonight:   nohup uv run python -m harness.overnight_repro &
(or via the com.dwijen.overnight-repro launchd plist)
"""

import csv
import datetime as dt
import os
import time

import mlx.core as mx

from harness.bandwidth_probe import run_copy
from harness.timing import time_kernel

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "telemetry", "repro.csv")
CYCLE_MIN = float(os.environ.get("REPRO_CYCLE_MIN", "5"))
END_HOUR = int(os.environ.get("REPRO_END_HOUR", "8"))

N_COPY = 256 * 1024 * 1024 // 4         # 256MB buffer: >> dispatch floor
GEMM = 3072                              # fp16 square matmul, ~5ms class


def probes():
    x = mx.random.normal((N_COPY,)).astype(mx.float32)
    a = mx.random.normal((GEMM, GEMM)).astype(mx.float16)
    b = mx.random.normal((GEMM, GEMM)).astype(mx.float16)
    mx.eval(x, a, b)
    return [("copy256MB", run_copy, (x,)),
            ("gemm1536f16", lambda p, q: p @ q, (a, b))]


def main() -> None:
    from harness.nax_check import require_nax
    require_nax()
    ps = probes()
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["ts", "probe", "median_ms", "min_ms", "iqr_rel", "llama_up"])
    start = dt.datetime.now()
    print(f"[repro] started {start:%F %T}, cycle={CYCLE_MIN}min, until {END_HOUR:02d}:00")
    while True:
        now = dt.datetime.now()
        if now.hour == END_HOUR and (now - start).total_seconds() > 3600:
            print("[repro] end hour reached")
            break
        llama = int(os.popen("pgrep -xq llama-server && echo 1 || echo 0").read().strip() or 0)
        rows = []
        for name, fn, args in ps:
            r = time_kernel(fn, *args, iters=30, warmup=5, warmup_seconds=1.5)
            rows.append([now.isoformat(timespec="seconds"), name,
                         f"{r['median_s']*1e3:.4f}", f"{r['min_s']*1e3:.4f}",
                         f"{r['iqr_rel']:.4f}", llama])
        with open(OUT, "a", newline="") as f:
            csv.writer(f).writerows(rows)
        time.sleep(CYCLE_MIN * 60)


if __name__ == "__main__":
    main()
