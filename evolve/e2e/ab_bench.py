"""Interleaved A/B: stock mlx-lm vs project kernels (moe_ffn + sdpa).

For each context depth: build a synthetic prompt of ~N tokens, prefill
once per arm per rep (prefill is stock in both arms — patches are
decode-only), decode GEN tokens greedily, record decode tok/s and TTFT.
Arms alternate A/B/B/A per rep pair to cancel drift. Output rows go to
telemetry/e2e_ab.jsonl.

Run:   uv run python -m evolve.e2e.ab_bench [--ctx 512 16384 32768]
       [--reps 5] [--gen 128] [--moe-only | --sdpa-only]
"""

import argparse
import subprocess as _sp
import sys as _s
sys_path_added = False
import json
import os
import statistics
import time

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

from evolve.e2e import patch_mlx_lm
from harness.membudget import check as membudget_check

MODEL = os.path.expanduser("~/models/qwen3.6-35b-mlx-4bit")
OUT = os.path.join(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))), "telemetry", "e2e_ab.jsonl")


def build_prompt(tokenizer, n_tokens):
    base = ("The study of memory bandwidth in unified architectures "
            "reveals subtle scheduling interactions. ")
    text = base * (n_tokens // 15 + 2)
    toks = tokenizer.encode(text)[:n_tokens]
    return tokenizer.decode(toks)


def run_arm(model, tokenizer, prompt, gen, patched, moe, sdpa):
    if patched:
        patch_mlx_lm.apply(moe=moe, sdpa=sdpa)
        patch_mlx_lm.reset_counts()
    try:
        sampler = make_sampler(temp=0.0)
        t0 = time.perf_counter()
        ttft = None
        last = None
        text = []
        for r in stream_generate(model, tokenizer, prompt, max_tokens=gen,
                                 sampler=sampler):
            if ttft is None:
                ttft = time.perf_counter() - t0
            last = r
            text.append(r.text)
        calls = dict(patch_mlx_lm.CALLS) if patched else {"moe": 0, "sdpa": 0}
        if patched:
            # A patch that never fires looks like a perfect 1.00x result.
            # (2026-07-24: qwen3_moe models silently ran stock all day.)
            if moe and calls["moe"] == 0:
                raise SystemExit("PATCH DID NOT FIRE: moe kernel never called "
                                 "- model family not covered by patch_mlx_lm")
            if sdpa and calls["sdpa"] == 0:
                raise SystemExit("PATCH DID NOT FIRE: sdpa kernel never called "
                                 "- model family not covered by patch_mlx_lm")
        return dict(decode_tps=last.generation_tps, ttft_s=ttft,
                    prefill_tps=last.prompt_tps, n_gen=last.generation_tokens,
                    text_hash=hash("".join(text)) & 0xFFFFFFFF,
                    moe_calls=calls["moe"], sdpa_calls=calls["sdpa"])
    finally:
        if patched:
            patch_mlx_lm.restore()


def _preflight(force=False):
    """Refuse to bench while other GPU workloads run (panic 2026-07-24)."""
    pats = "run_campaign.py|eval_worker.py|llama-server|run_night"
    r = _sp.run(["pgrep", "-fl", pats], capture_output=True, text=True)
    others = [l for l in r.stdout.splitlines() if str(os.getpid()) not in l.split()[:1]]
    if others and not force:
        raise SystemExit(
            "GPU busy with other workloads (use --force to override):\n"
            + "\n".join(others[:5]))


def main():
    from harness.nax_check import require_nax
    require_nax()
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, nargs="+", default=[512, 16384, 32768])
    ap.add_argument("--model", default="/Users/dwijen/models/qwen3.6-35b-mlx-4bit")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--moe-only", action="store_true")
    ap.add_argument("--sdpa-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--stock-only", action="store_true",
                    help="bisect: run ONLY stock mlx-lm (no patches touch GPU)")
    ap.add_argument("--patched-only", action="store_true",
                    help="bisect: run ONLY the patched arm")
    args = ap.parse_args()
    _preflight(args.force)
    global MODEL
    MODEL = args.model
    # Over-budget working sets caused BOTH 2026-07-24 kernel panics.
    # Checked at the deepest context before any weight is loaded.
    membudget_check(MODEL, max(args.ctx), force=args.force)
    moe, sdpa = not args.sdpa_only, not args.moe_only

    print(f"loading {MODEL} ...")
    model, tokenizer = load(MODEL)
    print("loaded")

    for ctx in args.ctx:
        prompt = build_prompt(tokenizer, ctx)
        rows = {False: [], True: []}
        hashes = {False: set(), True: set()}
        # which arms run (bisect control)
        arms = [False, True]
        if args.stock_only:
            arms = [False]
        elif args.patched_only:
            arms = [True]
        for p in arms:  # warmup (compile kernels, page weights)
            run_arm(model, tokenizer, build_prompt(tokenizer, 64), 8, p, moe, sdpa)
        for rep in range(args.reps):
            order = arms if rep % 2 == 0 else arms[::-1]
            for patched in order:
                r = run_arm(model, tokenizer, prompt, args.gen, patched,
                            moe, sdpa)
                rows[patched].append(r)
                hashes[patched].add(r["text_hash"])
                with open(OUT, "a") as f:
                    f.write(json.dumps(dict(
                        ts=time.strftime("%Y-%m-%dT%H:%M:%S"), ctx=ctx,
                        patched=patched, moe=moe, sdpa=sdpa, **r)) + "\n")
        s = statistics.median([r["decode_tps"] for r in rows[False]]) if rows[False] else 0
        p = statistics.median([r["decode_tps"] for r in rows[True]]) if rows[True] else 0
        if rows[False] and rows[True]:
            same = hashes[False] == hashes[True]
            print(f"ctx={ctx:>6}: stock {s:.2f} tok/s | patched {p:.2f} tok/s "
                  f"| speedup {p/s:.4f}x | outputs identical: {same}")
        else:
            arm = "stock" if rows[False] else "patched"
            print(f"ctx={ctx:>6}: {arm}-only {(s or p):.2f} tok/s "
                  f"({len(rows[False] or rows[True])} reps clean)")
            same = True
        if rows[False] and rows[True] and not same:
            print(f"   WARNING ctx={ctx}: output hashes differ "
                  f"(stock {sorted(hashes[False])}, patched {sorted(hashes[True])})")


if __name__ == "__main__":
    main()
