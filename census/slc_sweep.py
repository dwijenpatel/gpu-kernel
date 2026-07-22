"""Census polish: fine working-set sweep to localize the SLC cliff."""

import mlx.core as mx  # noqa: F401  (device init)

from census.bandwidth import run as bw_run

SIZES = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]


def run(smoke=False):
    sizes = [2, 8, 32] if smoke else SIZES
    rows = []
    for s in sizes:
        for r in bw_run(s, iters=8 if smoke else 25,
                        warmup_seconds=0.3 if smoke else 1.0):
            if r["probe"] in ("bw_copy", "bw_gather"):
                rows.append(r)
    return rows


def main(smoke=False):
    print(f"{'probe':<10} {'size':>6} {'GB/s':>8}")
    for r in run(smoke):
        print(f"{r['probe']:<10} {r['size_mb']:>5}M {r['gbs']:>8.1f}")


if __name__ == "__main__":
    import sys
    main(smoke="--smoke" in sys.argv)
