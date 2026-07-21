"""Measurement harness v1 (MLX wall-clock; metal-cpp counters come in v2).

Design contract (project/design.md §5.1):
- loop-N timing for small kernels
- interleaved A/B tournaments with paired medians (mandatory on laptop:
  absolute timings drift with thermals; paired comparisons don't)
"""

import statistics
import time

import mlx.core as mx


def time_once(fn, *args) -> float:
    """Seconds for one evaluated call (includes MLX dispatch + GPU)."""
    mx.synchronize()
    t0 = time.perf_counter()
    mx.eval(fn(*args))
    mx.synchronize()
    return time.perf_counter() - t0


def time_kernel(fn, *args, iters: int = 50, warmup: int = 10,
                warmup_seconds: float = 0.0) -> dict:
    """Median/min/spread over `iters` timed calls after `warmup`.
    warmup_seconds: additionally spin at least this long before sampling
    (Apple GPUs downclock when idle; a fixed iteration count does not
    restore DVFS state after a cold gap — measured 36% drift without)."""
    for _ in range(warmup):
        mx.eval(fn(*args))
    mx.synchronize()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < warmup_seconds:
        mx.eval(fn(*args))
    mx.synchronize()
    samples = [time_once(fn, *args) for _ in range(iters)]
    med = statistics.median(samples)
    return {
        "median_s": med,
        "min_s": min(samples),
        "iqr_rel": (statistics.quantiles(samples, n=4)[2]
                    - statistics.quantiles(samples, n=4)[0]) / med,
        "n": iters,
    }


def ab_tournament(fn_a, fn_b, *args, rounds: int = 31, warmup: int = 10) -> dict:
    """Interleaved paired comparison: one A and one B per round, adjacent
    in time, so thermal/clock drift cancels. Returns per-round ratio
    median and a sign-test count. ratio < 1.0 means A is faster."""
    for _ in range(warmup):
        mx.eval(fn_a(*args)); mx.eval(fn_b(*args))
    mx.synchronize()
    ratios = []
    a_wins = 0
    for _ in range(rounds):
        ta = time_once(fn_a, *args)
        tb = time_once(fn_b, *args)
        ratios.append(ta / tb)
        a_wins += ta < tb
    return {
        "ratio_median": statistics.median(ratios),
        "a_wins": a_wins,
        "rounds": rounds,
        "decisive": abs(a_wins - rounds / 2) > rounds ** 0.5,  # ~2 sigma
    }
