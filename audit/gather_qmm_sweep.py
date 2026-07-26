"""Does MoE prefill efficiency depend on ROWS PER EXPERT? Read from source,
tested here.

WHY THIS PROBE EXISTS. 26.1s of Qwen3.6-35B's 58.1s warm TTFT at 32k was
unexplained after GEMM and attention were accounted for. Reading MLX's
Metal source produced a specific candidate, in
`mlx/backend/metal/kernels/quantized_nax.h`, `affine_gather_qmm_rhs_nax`:

    while (n < tgp_bm) {                       // tgp_bm = BM = 64
        ...                                    // scan the run of equal indices
        for (int k = 0; k < K_it; k++) { ... }  // FULL K loop, every run
        Dtile.store_slice(..., m_lo_lim, m_hi_lim);   // keep only the run
    }

The K loop runs once per DISTINCT EXPERT in a 64-row tile, computing all 64
rows each time and storing only the run's slice. So useful work is about
`run_length / BM`, and the run length is set by the CALLER:

    rows per expert = prefill_step * top_k / num_experts

Qwen3.6-35B at prefill_step=512 gives 512*8/256 = 16 rows against BM=64.
The non-Neural-Accelerator path uses BM=16 (`quantized.cpp:1373` vs
`:1220`); both carry the comment `// TODO: Tune the block sizes`, so this
is untuned rather than intended, and the NA path — the one M5 takes — is
the more sensitive of the two.

WHAT WOULD FALSIFY IT. A flat curve. If throughput does not move with rows
per expert, the model is wrong and the residual is elsewhere. The
prediction is `eff ~ R/(R+BM-1)`: roughly 4x between R=4 and R=64.

THE ALIGNMENT CONTROL IS THE SHARP TEST. Runs of exactly 64 that START on
64-row boundaries put one expert in each tile; the same runs shifted by 32
straddle two. Identical arithmetic, identical run length, identical byte
traffic — only tile alignment differs. If the aligned case is materially
faster, tile straddling is the mechanism and nothing else can explain it.
A throughput curve alone could still be some other size effect.

The skewed case is here because real routers are not balanced, and a
uniform run length is the friendliest possible case for the kernel.

    uv run python -m audit.gather_qmm_sweep [--smoke]
"""

import argparse
import csv
import os
import time

import mlx.core as mx
import numpy as np

from audit.chain_audit import _time_strips
from audit.shapes import PEAK_T16
from harness.gpulock import gpu_lock

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "telemetry", "gather_qmm_sweep.csv")

# Qwen3.6-35B-A3B's real MoE shape, from its config.json.
D, FF, E, TOPK = 2048, 512, 256, 8
GROUP, BITS = 64, 4
BM_NAX = 64                      # the block size the source uses on the NA path
ROW_TOL = 0.05                   # between fp16 rounding (~5e-3) and a wrong row (~1)


def _quant_expert_stack(out_dims, in_dims, rng):
    w = mx.array(rng.standard_normal((E, out_dims, in_dims),
                                     dtype=np.float32) * 0.02).astype(mx.float16)
    return mx.quantize(w, group_size=GROUP, bits=BITS)


def _indices(rows_per_expert, shift=0, skew=False, rng=None):
    """Sorted expert indices, one entry per row, mimicking `_gather_sort`.

    `shift` truncates the FIRST run so every later run straddles a BM
    boundary, which is the alignment control. `skew` gives a 4:1 spread of
    run lengths at the same total, because balanced routing is the
    kernel's best case and real routers are not balanced.
    """
    if skew:
        # counts summing to E*rows_per_expert, ranging over roughly 0.4x-1.6x
        base = np.linspace(0.4, 1.6, E)
        counts = np.maximum(1, np.round(base / base.sum()
                                        * E * rows_per_expert)).astype(int)
    else:
        counts = np.full(E, rows_per_expert, dtype=int)
    if shift:
        counts[0] = max(1, counts[0] - shift)
    return mx.array(np.repeat(np.arange(E), counts).astype(np.uint32))


def probe(rows_per_expert, strip, rounds, warmup_s, rng, shift=0, skew=False):
    """Chained up-projection then down-projection, the real MoE pair.

    Chained rather than single-call: single-call timing inflated this
    project's headroom by 20-65 points once already (METHODOLOGY section 2).
    The pair also makes the chain type-correct — the up output (N=FF) is
    exactly the down input (K=FF), so no reshape sits between the two
    kernels to contaminate the measurement.
    """
    idx = _indices(rows_per_expert, shift=shift, skew=skew, rng=rng)
    n_rows = int(idx.size)
    wu, su, *bu = _quant_expert_stack(FF, D, rng)
    wd, sd, *bd = _quant_expert_stack(D, FF, rng)
    bu = bu[0] if bu else None
    bd = bd[0] if bd else None
    x0 = mx.array(rng.standard_normal((n_rows, 1, D), dtype=np.float32)
                  ).astype(mx.float16)
    mx.eval(wu, su, wd, sd, x0, idx)

    n = max(1, strip // 2)

    def strip_fn():
        x = x0
        for _ in range(n):
            h = mx.gather_qmm(x, wu, su, bu, rhs_indices=idx, transpose=True,
                              group_size=GROUP, bits=BITS, sorted_indices=True)
            x = mx.gather_qmm(h, wd, sd, bd, rhs_indices=idx, transpose=True,
                              group_size=GROUP, bits=BITS, sorted_indices=True)
        mx.eval(x)

    strip_fn()                                  # untimed: first call compiles
    mx.synchronize()
    med, sig = _time_strips(strip_fn, rounds, warmup_s)
    per = med / n
    flops = 2 * n_rows * (D * FF + FF * D)      # up + down
    del wu, su, wd, sd, x0, idx
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    return flops / per / 1e12, sig, per, n_rows


def verify(rows_per_expert, rng, skew=False):
    """Sorted-path output must match the unsorted path row-for-row.

    This exists because the sweep only measures SPEED, and the thing being
    changed is a tile size: a wrong BM produces plausible numbers fast.
    `sorted_indices=False` dispatches an entirely different kernel
    (`gather_qmm`, not `gather_qmm_rhs`), so it is an independent
    reference rather than the same code checked against itself.

    The tolerance is NOT a fudge factor, and it is not guessed. Bit
    equality was tried first and FAILED ON STOCK MLX at every run length
    (max abs 3.9e-3 to 5.9e-3): the two kernels accumulate over K in a
    different order, so fp16 rounding differs legitimately. What the gate
    must separate is rounding from corruption, and those live decades
    apart. Outputs here are order 0.9 in magnitude, so a row assigned the
    wrong expert, dropped, or written from the wrong tile lands O(1)
    wrong, while honest disagreement sits at ~5e-3. ROW_TOL sits between
    them, and the row count is reported rather than just the max, because
    a tile-boundary bug corrupts specific rows and leaves the rest exact.
    """
    idx = _indices(rows_per_expert, skew=skew, rng=rng)
    n_rows = int(idx.size)
    w, s, *b = _quant_expert_stack(FF, D, rng)
    b = b[0] if b else None
    x = mx.array(rng.standard_normal((n_rows, 1, D), dtype=np.float32)
                 ).astype(mx.float16)
    mx.eval(w, s, x, idx)
    kw = dict(rhs_indices=idx, transpose=True, group_size=GROUP, bits=BITS)
    got = mx.gather_qmm(x, w, s, b, sorted_indices=True, **kw)
    ref = mx.gather_qmm(x, w, s, b, sorted_indices=False, **kw)
    mx.eval(got, ref)
    g, r = np.array(got, copy=False), np.array(ref, copy=False)
    if g.shape != r.shape:
        return False, float("nan"), n_rows, -1
    d = np.abs(g.astype(np.float32) - r.astype(np.float32))
    err = float(d.max())
    bad_rows = int((d.reshape(n_rows, -1).max(axis=1) > ROW_TOL).sum())
    del w, s, x, idx, got, ref
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    return bad_rows == 0, err, n_rows, bad_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--R", type=int, nargs="+",
                    default=[4, 8, 16, 32, 64, 128, 256])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    strip = 4 if args.smoke else 16
    rounds = 3 if args.smoke else 8
    ws = 0.2 if args.smoke else 0.6
    rng = np.random.default_rng(0)

    rows = []
    with gpu_lock(tag="gather_qmm_sweep"):
        # Correctness first: a wrong tile size is fast and plausible.
        print("correctness: sorted path vs unsorted path (a different kernel)")
        bad, worst = 0, 0.0
        for R in (4, 15, 16, 17, 31, 32, 33, 63, 64, 100):
            for skew in (False, True):
                ok, err, n, nbad = verify(R, rng, skew=skew)
                worst = max(worst, err)
                if not ok:
                    bad += 1
                    print(f"  FAIL R={R} skew={skew} rows={n} "
                          f"corrupt_rows={nbad} max_abs={err:.3e}")
        if bad:
            raise SystemExit(f"{bad} correctness failures — not timing anything.")
        print(f"  PASS: 0 corrupt rows over 10 run lengths x balanced/skewed; "
              f"worst elementwise {worst:.1e} (fp16 accumulation order, "
              f"stock MLX shows 3.9e-3 to 5.9e-3)\n")

        print(f"gather_qmm, E={E} K={D} N={FF} {BITS}-bit g{GROUP}, sorted, "
              f"ceiling {PEAK_T16} TFLOPS fp16")
        print(f"BM on the NA path is {BM_NAX}; predicted eff ~ R/(R+{BM_NAX-1})\n")
        print(f"{'rows/expert':>12} {'prefill_step':>13} {'TFLOPS':>9} "
              f"{'%ceil':>7} {'predicted':>10} {'sigma':>7}")
        print("-" * 64)
        for R in args.R:
            tf, sig, per, n_rows = probe(R, strip, rounds, ws, rng)
            pred = R / (R + BM_NAX - 1)
            step = R * E // TOPK
            print(f"{R:>12} {step:>13} {tf:>9.2f} {100*tf/PEAK_T16:>6.1f}% "
                  f"{100*pred:>9.0f}% {100*sig:>6.2f}%")
            rows.append(dict(case="uniform", rows_per_expert=R, shift=0,
                             prefill_step=step, n_rows=n_rows,
                             tflops=round(tf, 3),
                             pct_ceiling=round(100 * tf / PEAK_T16, 1),
                             predicted_eff=round(100 * pred, 1),
                             ms=round(per * 1e3, 4), sigma=round(sig, 5)))

        # The control. Same run length, same bytes, same arithmetic; only
        # whether a run sits inside one 64-row tile or straddles two.
        print(f"\nalignment control at R={BM_NAX} "
              "(identical work, only tile phase differs)")
        print("-" * 64)
        for shift, lbl in ((0, "aligned to BM"), (BM_NAX // 2, "straddling")):
            tf, sig, per, n_rows = probe(BM_NAX, strip, rounds, ws, rng,
                                         shift=shift)
            print(f"  {lbl:<22} {tf:>9.2f} TF {100*tf/PEAK_T16:>6.1f}% "
                  f"sigma {100*sig:.2f}%")
            rows.append(dict(case="align", rows_per_expert=BM_NAX, shift=shift,
                             prefill_step=BM_NAX * E // TOPK, n_rows=n_rows,
                             tflops=round(tf, 3),
                             pct_ceiling=round(100 * tf / PEAK_T16, 1),
                             predicted_eff=100.0 if shift == 0 else 50.0,
                             ms=round(per * 1e3, 4), sigma=round(sig, 5)))

        # Balanced routing is the kernel's best case; real routers are not.
        print("\nskewed run lengths (4:1 spread, same total rows)")
        print("-" * 64)
        for R in (16, 64):
            tf, sig, per, n_rows = probe(R, strip, rounds, ws, rng, skew=True)
            print(f"  R~{R:<20} {tf:>9.2f} TF {100*tf/PEAK_T16:>6.1f}% "
                  f"sigma {100*sig:.2f}%")
            rows.append(dict(case="skew", rows_per_expert=R, shift=0,
                             prefill_step=R * E // TOPK, n_rows=n_rows,
                             tflops=round(tf, 3),
                             pct_ceiling=round(100 * tf / PEAK_T16, 1),
                             predicted_eff=round(100 * R / (R + BM_NAX - 1), 1),
                             ms=round(per * 1e3, 4), sigma=round(sig, 5)))

    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["ts"] + list(rows[0].keys()))
        if new:
            w.writeheader()
        for r in rows:
            w.writerow(dict(ts=time.strftime("%Y-%m-%dT%H:%M:%S"), **r))
    print(f"\nwrote {len(rows)} rows -> {OUT}")


if __name__ == "__main__":
    main()
