"""Reduce telemetry/hierarchy.csv to per-probe medians with cross-round
spread, and derive the quantities the architecture doc needs.

A value is reported only when rounds agree; the cross-round spread
(max-min)/median is printed beside every number so the census bar
(low single-digit percent) is checkable by eye.
"""

import csv
import os
import statistics
from collections import defaultdict

CSV_PATH = os.path.join(os.path.dirname(__file__), "..",
                        "telemetry", "hierarchy.csv")


def load():
    g = defaultdict(list)
    with open(CSV_PATH) as f:
        for row in csv.DictReader(f):
            g[(row["probe"], int(row["param"]))].append(float(row["value"]))
    out = {}
    for k, vs in g.items():
        med = statistics.median(vs)
        spread = (max(vs) - min(vs)) / med if med else 0.0
        out[k] = (med, spread, len(vs))
    return out


def series(data, probe):
    return sorted((p, v) for (pr, p), (v, s, n) in data.items() if pr == probe), \
           {p: s for (pr, p), (v, s, n) in data.items() if pr == probe}


def show(title, rows, unit, fmt="{:>9.2f}"):
    print(f"\n== {title} ({unit})")
    for p, v, s in rows:
        flag = "" if s < 0.06 else "   <-- spread above census bar"
        print(f"   {p:>8}  " + fmt.format(v) + f"   ±{s*100:4.1f}%{flag}")


def main():
    d = load()

    for probe, title, unit in [
            ("p1_chase", "P1 latency staircase (working set KiB)", "ns/hop"),
            ("p2_tg_chase", "P2 threadgroup-memory chase (KiB)", "ns/hop"),
            ("p3_tg_bw", "P3 threadgroup-memory read BW", "GB/s aggregate"),
            ("p3_dev_bw", "P3 device read BW, same footprint", "GB/s aggregate"),
            ("p4_occupancy", "P4 fixed work vs tg allocation (KiB)", "ms"),
            ("p5_regs", "P5 FMA slot cost vs live registers", "ns/slot"),
            ("p7_full", "P7 full-random chase (MiB)", "ns/hop"),
            ("p7_page", "P7 page-local chase (MiB)", "ns/hop")]:
        s, sp = series(d, probe)
        if s:
            show(title, [(p, v, sp[p]) for p, v in s], unit)

    for kb in (64, 128, 512):
        s, sp = series(d, f"p6_l2_{kb}kb")
        if s:
            show(f"P6 per-threadgroup stream BW, {kb} KiB footprint "
                 "(concurrent tgs)", [(p, v, sp[p]) for p, v in s], "GB/s per tg")

    # -------- derived quantities --------
    print("\n==== derived ====")
    s, _ = series(d, "p1_chase")
    if s:
        lat = dict(s)
        steps = [(a, b, lat[b] / lat[a]) for a, b in zip(
            [p for p, _ in s], [p for p, _ in s][1:]) if lat[b] / lat[a] > 1.25]
        for a, b, r in steps:
            print(f"  P1 knee: {a} -> {b} KiB   x{r:.2f}")
    s4, _ = series(d, "p4_occupancy")
    if s4:
        base = s4[0][1]
        print("  P4 residency staircase (time / smallest-allocation time):")
        for p, v in s4:
            print(f"     {p:>3} KiB  x{v/base:.2f}")
    s5, _ = series(d, "p5_regs")
    if s5:
        best_i = min(range(len(s5)), key=lambda i: s5[i][1])
        best = s5[best_i][1]
        print(f"  P5 best throughput at {s5[best_i][0]} live floats/thread")
        for p, v in s5[best_i + 1:]:
            if v > 1.2 * best:
                print(f"  P5 degradation from {p} live floats/thread "
                      f"(x{v/best:.2f} vs best)")
    f, _ = series(d, "p7_full")
    g, _ = series(d, "p7_page")
    if f and g:
        gp = dict(g)
        print("  P7 translation cost (full - page, ns/hop):")
        for p, v in f:
            if p in gp:
                print(f"     {p:>4} MiB  {v - gp[p]:+7.1f}")


if __name__ == "__main__":
    main()
