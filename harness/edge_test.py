"""Find the exact memory edge for a model, attended, without killing the machine.

WHY THIS EXISTS. Two IOGPU kernel panics and one hard freeze on
2026-07-24/25 all came from the same place: a working set that outgrew
what the machine could hold, with nothing configured to stop it. The
reason nothing stopped it is that MLX's own guard rail is off by
default. On this machine:

    physical RAM        24.00 GiB
    wired limit         20.80 GiB   (sysctl iogpu.wired_limit_mb)
    MLX memory_limit    22.80 GiB   <-- 1.5x working set, the default

An allocation only raises above 22.80 GiB. Below that MLX will happily
go past the 20.80 GiB wired limit, which forces Metal to evict and
re-wire buffers (the refcount race that panics IOGPUFamily), and past
the point where macOS still has its 2.4 GiB non-pageable floor (the
freeze). Both failure modes are reachable with the stock settings.

So the first thing this harness does is lower `memory_limit`. Be precise
about what that buys, because it is less than it sounds. MLX's own
wording: allocations raise "if the memory limit is exceeded AND there is
no more RAM (including swap when available)". With swap available MLX
goes PAST the limit and pages instead of raising. Measured 2026-07-25:
with the rail at 20.50 GiB a 64k run peaked at 20.71 and never raised.

So `memory_limit` is a soft guideline, not a hard cap, and the real
protection here is the abort check below, which compares measured peak
against the rail after each rung. That is reactive, one rung late. The
margin is what actually keeps the machine alive.

MEASURED, NOT ESTIMATED. Earlier capacity work added up weights on disk
plus a KV formula. That is an estimate and it was wrong by 1.7 GiB once
already. `mx.get_peak_memory()` reports what was actually allocated, so
the ladder below records facts.

PROTOCOL. Load once, then walk the context ladder in one process,
recording peak memory and OS pressure at every rung. The first rung
that raises, or that trips an abort threshold, is the edge. Run with an
operator watching, nothing else open, and a terminal ready.

    uv run python -m harness.edge_test --dry-run          # arithmetic only, no GPU
    uv run python -m harness.edge_test --model ~/models/qwen3.6-35b-mlx-4bit
    uv run python -m harness.edge_test --kv-bits 8 --ctx 4096 16384 32768
"""

import argparse
import json
import os
import subprocess
import time

GIB = 1024 ** 3
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "telemetry", "edge_test.jsonl")

# Abort before the machine is in trouble, not after.
#
# Free-percentage is deliberately NOT an abort. It measures utilisation, not
# distress: a legitimate 19 GiB model on a 24 GiB machine reads 7-10% forever.
# On 2026-07-25 it halted a run at ctx=16384 that was 1.27 GiB below the rail
# while swap growth was FALLING (195 -> 187 -> 155 MB). It is kept as a warning.
#
# The two real signals: swap climbing means the machine is paging, and peak
# approaching the wired limit means Metal is about to start evicting, which is
# the documented trigger for the IOGPU panic.
WARN_FREE_PCT = 8
MAX_SWAP_GROWTH_MB = 512
RAIL_MARGIN_GIB = 0.20


def os_mem():
    """Live pressure: free %, non-pageable floor, swap in use."""
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page, wired = 16384, 0
    for line in out.splitlines():
        if "page size of" in line:
            page = int(line.split("page size of")[1].split()[0])
        if "Pages wired down" in line:
            wired = int(line.split(":")[1].strip().rstrip(".")) * page
    sw = subprocess.run(["sysctl", "-n", "vm.swapusage"],
                        capture_output=True, text=True).stdout
    used = float(sw.split("used =")[1].split("M")[0].strip()) if "used =" in sw else 0.0
    mp = subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True).stdout
    free = 100
    for line in mp.splitlines():
        if "free percentage" in line:
            free = int(line.split(":")[1].strip().rstrip("%"))
    return dict(free_pct=free, os_wired_gib=wired / GIB, swap_mb=used)


def log(rec):
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")


def plan(model, ctxs, mem_limit_gib):
    """What we expect, so the measured numbers have something to contradict."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from harness.membudget import estimate
    print(f"{'ctx':>8} {'predicted total':>16} {'vs mem_limit':>14}")
    for c in ctxs:
        e = estimate(model, c)
        gib = e["total_gb"] * 1e9 / GIB
        print(f"{c:>8} {gib:>13.2f} GiB {gib - mem_limit_gib:>+13.2f}")
    print("\nPrediction is arithmetic over on-disk weights. It has been wrong by "
          "1.7 GiB before.\nThe run below measures instead.")


def run(args):
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    base = os_mem()
    ceiling = args.mem_limit_gib
    prev = mx.set_memory_limit(int(ceiling * GIB))
    if args.cache_limit_gib is not None:
        mx.set_cache_limit(int(args.cache_limit_gib * GIB))
    print(f"[rails] memory_limit {prev/GIB:.2f} -> {ceiling:.2f} GiB "
          f"(soft: MLX pages past this rather than raising while swap exists)")
    print(f"[rails] cache_limit  {mx.set_cache_limit(mx.get_cache_memory())/GIB:.2f} GiB")
    print(f"[base ] free {base['free_pct']}%  os_wired {base['os_wired_gib']:.2f} GiB  "
          f"swap {base['swap_mb']:.0f} MB\n")

    mx.reset_peak_memory()
    t0 = time.perf_counter()
    model, tok = load(args.model)
    load_peak = mx.get_peak_memory() / GIB
    m = os_mem()
    print(f"[load ] {time.perf_counter()-t0:5.1f}s  peak {load_peak:5.2f} GiB  "
          f"active {mx.get_active_memory()/GIB:5.2f}  free {m['free_pct']}%")
    log(dict(ts=time.strftime("%Y-%m-%dT%H:%M:%S"), stage="load",
             model=os.path.basename(args.model), peak_gib=load_peak,
             kv_bits=args.kv_bits, max_kv_size=args.max_kv_size,
             mem_limit_gib=ceiling, **m))

    base_txt = ("The study of memory bandwidth in unified architectures reveals "
                "subtle scheduling interactions. ")
    print(f"\n{'ctx':>8} {'peak GiB':>9} {'Δ vs load':>10} {'free%':>6} "
          f"{'swap MB':>8} {'gen':>5}  verdict")
    print("-" * 72)
    for ctx in args.ctx:
        prompt = tok.decode(tok.encode(base_txt * (ctx // 15 + 2))[:ctx])
        mx.reset_peak_memory()
        try:
            r = None
            for r in stream_generate(model, tok, prompt, max_tokens=args.gen,
                                     sampler=make_sampler(temp=0.0),
                                     max_kv_size=args.max_kv_size,
                                     prefill_step_size=args.prefill_step,
                                     kv_bits=args.kv_bits):
                pass
            peak = mx.get_peak_memory() / GIB
            m = os_mem()
            swap_growth = m["swap_mb"] - base["swap_mb"]
            bad = (swap_growth > MAX_SWAP_GROWTH_MB
                   or peak > ceiling - RAIL_MARGIN_GIB)
            verdict = ("ABORT" if bad
                       else "warn" if m["free_pct"] < WARN_FREE_PCT else "ok")
            print(f"{ctx:>8} {peak:>9.2f} {peak-load_peak:>+10.2f} "
                  f"{m['free_pct']:>5}% {swap_growth:>8.0f} "
                  f"{r.generation_tokens:>5}  {verdict}")
            log(dict(ts=time.strftime("%Y-%m-%dT%H:%M:%S"), stage="ctx", ctx=ctx,
                     peak_gib=peak, tps=r.generation_tps,
                     n_gen=r.generation_tokens, ok=not bad,
                     kv_bits=args.kv_bits, max_kv_size=args.max_kv_size,
                     prefill_step=args.prefill_step,
                     mem_limit_gib=ceiling, swap_growth_mb=swap_growth, **m))
            if bad:
                print("\n  Abort threshold crossed. The edge is at or just below "
                      f"ctx={ctx}. Stopping while the machine is still healthy.")
                return
        except Exception as e:  # noqa: BLE001 - a clean OOM is the SUCCESS case
            m = os_mem()
            print(f"{ctx:>8} {'-':>9} {'-':>10} {m['free_pct']:>5}% "
                  f"{m['swap_mb']-base['swap_mb']:>8.0f} {'-':>7}  RAISED")
            print(f"\n  {type(e).__name__}: {str(e)[:160]}")
            print("  This is the intended outcome: MLX refused rather than "
                  "driving the machine into eviction churn.")
            log(dict(ts=time.strftime("%Y-%m-%dT%H:%M:%S"), stage="ctx", ctx=ctx,
                     raised=type(e).__name__, msg=str(e)[:300],
                     kv_bits=args.kv_bits, max_kv_size=args.max_kv_size,
                     mem_limit_gib=ceiling, **m))
            return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/models/qwen3.6-35b-mlx-4bit"))
    ap.add_argument("--ctx", type=int, nargs="+",
                    default=[4096, 8192, 16384, 32768])
    ap.add_argument("--gen", type=int, default=24)
    ap.add_argument("--kv-bits", type=int, default=None,
                    help="quantize the KV cache (8 or 4); halves or quarters KV")
    ap.add_argument("--max-kv-size", type=int, default=None,
                    help="rotating KV cache cap, bounds KV regardless of ctx")
    ap.add_argument("--prefill-step", type=int, default=2048,
                    help="prefill chunk size. Transient logits are "
                         "chunk x vocab x 4 bytes, which on a 248k-vocab model "
                         "is 1.9 GiB at the default 2048.")
    ap.add_argument("--cache-limit-gib", type=float, default=None,
                    help="cap MLX's retained buffer cache; 0 disables it")
    ap.add_argument("--mem-limit-gib", type=float, default=None,
                    help="HARD rail: MLX raises above this instead of "
                         "overcommitting. Defaults to just under the wired "
                         "limit, which is the number that actually matters.")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.mem_limit_gib is None:
        # Pin the rail to the WIRED limit, not to physical RAM. Exceeding the
        # wired limit is what forces Metal to evict and re-wire buffers, and
        # that eviction churn is the documented trigger for the IOGPU panic.
        # Staying under it removes the panic mechanism rather than reacting to
        # its symptoms. 0.3 GiB of margin covers allocator slop.
        from harness.device import wired_limit_gib
        args.mem_limit_gib = round(wired_limit_gib() - 0.3, 2)
    if args.dry_run:
        plan(args.model, args.ctx, args.mem_limit_gib)
        return
    from harness.gpulock import gpu_lock
    with gpu_lock(tag="edge_test"):
        run(args)


if __name__ == "__main__":
    main()
