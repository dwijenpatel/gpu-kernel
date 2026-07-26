"""Sustained 32k generation: does the peak hold, and how fast is it?

The edge ladder proved Qwen3.6-35B fits at 32k (peak 19.75 GiB against a
20.50 GiB rail). It did not measure throughput: every rung generated one
token, because a prompt built from one repeated sentence makes the model
emit EOS immediately. So we know it fits and not what it costs.

Two deliberate choices here.

REAL CONTEXT, NOT REPEATED TEXT. The filler is this repo's own Python.
A prompt of one sentence repeated 2000 times is degenerate for a
Mixture-of-Experts model: identical tokens route to identical experts,
so the router never spreads and the measurement understates both the
memory and the time real traffic costs. Real source has a real token
distribution and a realistic shape for a coding agent, which is the
workload this project exists to serve.

A QUESTION ABOUT THAT CONTEXT. Throughput needs hundreds of generated
tokens to mean anything, and asking for code reliably produces them. More
important, the question is about the source in the prompt, so the model
must attend across all 32k tokens to answer it. A generic question after
32k of Python would let it ignore the context entirely, which would
measure prefill without measuring whether attention over that prefill
does any work. If n_gen comes back small the rate below is noise.

    uv run python -m harness.sustained
    uv run python -m harness.sustained --ctx 16384 --gen 200
"""

import argparse
import json
import os
import subprocess
import time

GIB = 1024 ** 3
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "telemetry", "sustained.jsonl")

# A real question about the code that precedes it, not a generic one. Two
# reasons. The model has to actually attend over the 32k tokens to answer, so
# attention is exercised rather than skipped, which is the whole point of
# testing at this context length. And asking for code guarantees a long answer,
# which throughput needs. A generic "tell me about yourself" after 32k of
# Python is incoherent and lets the model ignore the context entirely.
QUESTION = ("\n\n---\n\nBased on the Python source above, answer three things.\n\n"
            "1. How does the memory-budget preflight decide to refuse a run, and "
            "what are the two distinct failure modes it guards against?\n\n"
            "2. The shader-ALU throughput probe measured the wrong quantity for a "
            "while. What was wrong with it, and how was it fixed?\n\n"
            "3. Propose one concrete improvement to the audit harness and write "
            "the Python code for it.")


def real_context(tok, n_tokens):
    """This repo's Python, truncated to an exact token count."""
    src = []
    for d in ("audit", "harness", "census", "evolve", "verifier", "docs"):
        for root, _, fs in os.walk(os.path.join(ROOT, d)):
            if ".venv" in root or "__pycache__" in root:
                continue
            for f in sorted(fs):
                if f.endswith(".py"):
                    src.append(open(os.path.join(root, f)).read())
    ids = tok.encode("\n\n".join(src))
    if len(ids) < n_tokens:
        raise SystemExit(f"only {len(ids)} tokens of source, need {n_tokens}")
    return tok.decode(ids[:n_tokens])


def swap_mb():
    sw = subprocess.run(["sysctl", "-n", "vm.swapusage"],
                        capture_output=True, text=True).stdout
    return float(sw.split("used =")[1].split("M")[0].strip()) if "used =" in sw else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/models/qwen3.6-35b-mlx-4bit"))
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--gen", type=int, default=400)
    ap.add_argument("--prefill-step", type=int, nargs="+", default=[512],
                    help="one or more chunk sizes; swept with a single model "
                         "load. Two points cannot distinguish a curve from a "
                         "cliff, and this codebase already produced one cliff "
                         "(hd=192 sat 30 points below both its neighbours).")
    ap.add_argument("--mem-limit-gib", type=float, default=20.50)
    ap.add_argument("--force", action="store_true",
                    help="override the membudget refusal. The refusal exists because a soft memory limit does not stop an over-budget run.")
    ap.add_argument("--no-warmup", action="store_true",
                    help="skip the untimed pass; measures COLD, which includes "
                         "kernel compilation and is 17%% slower at 32k")
    args = ap.parse_args()

    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler
    from harness.gpulock import gpu_lock
    from harness import membudget

    with gpu_lock(tag="sustained"):
        mx.set_memory_limit(int(args.mem_limit_gib * GIB))
        sw0 = swap_mb()
        print(f"[rails] memory_limit {args.mem_limit_gib:.2f} GiB  "
              f"prefill_step {args.prefill_step}", flush=True)

        mx.reset_peak_memory()
        t0 = time.perf_counter()
        model, tok = load(args.model)
        load_peak = mx.get_peak_memory() / GIB
        print(f"[load ] {time.perf_counter()-t0:.1f}s  peak {load_peak:.2f} GiB",
              flush=True)

        n_ctx = args.ctx - len(tok.encode(QUESTION)) - 8
        prompt = real_context(tok, n_ctx) + QUESTION
        n_prompt = len(tok.encode(prompt))
        print(f"[promt] {n_prompt} tokens of real repo source + the question\n",
              flush=True)

        print(f"{'chunk':>7} {'TTFT':>8} {'prefill':>11} {'decode':>10} "
              f"{'peak':>9} {'vs rail':>8} {'gen':>5}", flush=True)
        print("-" * 64, flush=True)
        for step in args.prefill_step:
            # Gate BEFORE attempting, per step. `mx.set_memory_limit` above is
            # a soft limit: it pages once swap exists rather than raising, so
            # the try/except below never fires on an over-budget config. On
            # 2026-07-26 chunk 1024 at 32k was attempted on the assumption
            # that it would, and the machine thrashed until the kernel
            # watchdog panicked. The only working guard is refusing to start.
            try:
                membudget.check(args.model, args.ctx, chunk=step,
                                force=args.force, attended=True)
            except SystemExit as e:
                print(f"{step:>7} {'-':>8} {'-':>11} {'-':>10} {'-':>9} "
                      f"{'-':>8} REFUSED", flush=True)
                print(f"        {str(e).splitlines()[-1]}", flush=True)
                continue
            # Untimed pass first. The same config measured 70.2s cold and 58.1s
            # warm at 32k, a 17% artifact, because the first prefill at a new
            # shape compiles kernels. chain_audit has always used time-based
            # warmup; this harness was written without it and the omission
            # inflated an "unexplained" prefill residual by 12 seconds.
            if not args.no_warmup:
                for _ in stream_generate(model, tok, prompt, max_tokens=1,
                                         sampler=make_sampler(temp=0.0),
                                         prefill_step_size=step):
                    pass
            mx.reset_peak_memory()
            t0 = time.perf_counter()
            ttft, r, text = None, None, []
            try:
                for r in stream_generate(model, tok, prompt, max_tokens=args.gen,
                                         sampler=make_sampler(temp=0.0),
                                         prefill_step_size=step):
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    text.append(r.text)
            except Exception as e:  # noqa: BLE001 - a clean refusal is a result
                print(f"{step:>7} {'-':>8} {'-':>11} {'-':>10} {'-':>9} "
                      f"{'-':>8} RAISED  {type(e).__name__}", flush=True)
                continue
            peak = mx.get_peak_memory() / GIB
            print(f"{step:>7} {ttft:>7.1f}s {r.prompt_tps:>10.1f} "
                  f"{r.generation_tps:>9.1f} {peak:>8.2f}G "
                  f"{args.mem_limit_gib-peak:>+7.2f} {r.generation_tokens:>5}",
                  flush=True)
            with open(OUT, "a") as f:
                f.write(json.dumps(dict(
                    ts=time.strftime("%Y-%m-%dT%H:%M:%S"),
                    # A/B runs against a patched MLX flip kernel choices via
                    # env; without recording it, control and treatment rows
                    # are indistinguishable in this file.
                    mlx_env={k: v for k, v in os.environ.items()
                             if k.startswith("MLX_")} or None,
                    model=os.path.basename(args.model), ctx=args.ctx,
                    n_prompt=n_prompt, prefill_step=step, ttft_s=ttft,
                    prefill_tps=r.prompt_tps, decode_tps=r.generation_tps,
                    n_gen=r.generation_tokens, peak_gib=peak,
                    load_peak_gib=load_peak,
                    swap_growth_mb=swap_mb() - sw0)) + "\n")
        if len(args.prefill_step) > 1:
            print("\n  Throughput and feasibility are separate questions. Run this "
                  "at a context where every chunk fits to get the clean time "
                  "curve, then at the target context to find the largest chunk "
                  "that still fits under the rail.", flush=True)


if __name__ == "__main__":
    main()
