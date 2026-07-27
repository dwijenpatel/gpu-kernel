"""E2E A/B of the campaign-#3 prefill champion inside mlx-lm, one process.

One model load, two arms: stock attention first, then the patch applied
to the SAME loaded model — pairing eliminates load variance, binary
drift, and thermal ordering (the arms run minutes apart, and the stock
arm going first biases, if anything, AGAINST the patch).

Invocation is asserted, not assumed (2026-07-24: a patch that silently
never bound produced a day of stock-vs-stock readings). At 32k/step 512
the treatment arm must log ~640 prefill hook calls (64 chunks x 10
full-attention layers).

    PYTHONPATH=. <patched-venv-python> evolve/e2e/sustained_prefill_ab.py
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

import mlx.core as mx

from harness.sustained import QUESTION, real_context, swap_mb
from harness import membudget
from harness.gpulock import gpu_lock
import evolve.e2e.patch_mlx_lm as patch

GIB = 1024 ** 3
MODEL = os.path.expanduser("~/models/qwen3.6-35b-mlx-4bit")
CTX, STEP, GEN = 32768, 512, 400
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "telemetry", "e2e_ab.jsonl")


def run_arm(model, tok, prompt, sampler, stream_generate, label):
    # Per-arm warmup: the patched arm compiles + autotunes ~64 (M,L)
    # kernel shapes on its first pass; that cost is real but amortized
    # in serving, so it stays out of the timed pass here.
    for _ in stream_generate(model, tok, prompt, max_tokens=1,
                             sampler=sampler, prefill_step_size=STEP):
        pass
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    ttft, r, text = None, None, []
    for r in stream_generate(model, tok, prompt, max_tokens=GEN,
                             sampler=sampler, prefill_step_size=STEP):
        if ttft is None:
            ttft = time.perf_counter() - t0
        text.append(r.text)
    peak = mx.get_peak_memory() / GIB
    text = "".join(text)
    row = dict(ts=time.strftime("%Y-%m-%dT%H:%M:%S"), arm=label,
               model=os.path.basename(MODEL), ctx=CTX, prefill_step=STEP,
               ttft_s=round(ttft, 2), prefill_tps=round(r.prompt_tps, 1),
               decode_tps=round(r.generation_tps, 1), peak_gib=round(peak, 3),
               prefill_hook_calls=patch.CALLS["prefill"],
               mlx_env={k: v for k, v in os.environ.items()
                        if k.startswith("MLX_")} or None)
    with open(OUT, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"[{label:8s}] TTFT {ttft:6.1f}s  prefill {r.prompt_tps:6.1f} tps  "
          f"decode {r.generation_tps:5.1f} tps  peak {peak:.2f} GiB  "
          f"hook_calls {patch.CALLS['prefill']}", flush=True)
    print(f"[{label:8s}] text[:200]: {text[:200]!r}", flush=True)
    return ttft, text


def main():
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    membudget.check(MODEL, CTX, chunk=STEP, attended=True)
    with gpu_lock(tag="e2e_prefill_ab"):
        mx.set_memory_limit(int(20.50 * GIB))
        sw0 = swap_mb()
        t0 = time.perf_counter()
        model, tok = load(MODEL)
        print(f"[load    ] {time.perf_counter()-t0:.1f}s", flush=True)
        n_ctx = CTX - len(tok.encode(QUESTION)) - 8
        prompt = real_context(tok, n_ctx) + QUESTION
        sampler = make_sampler(temp=0.0)

        t_stock, txt_stock = run_arm(model, tok, prompt, sampler,
                                     stream_generate, "stock")

        patch.apply(moe=False, sdpa=True, decode=False, prefill=True)
        patch.reset_counts()
        t_patch, txt_patch = run_arm(model, tok, prompt, sampler,
                                     stream_generate, "prefill")
        # Quality gate: temp=0 on identical prompts. fp16-vs-bf16 rounding
        # may diverge tokens late; a GARBAGE attention arm diverges at
        # token one into incoherence. Prefix agreement is the cheap test.
        agree = 0
        for a, b in zip(txt_stock, txt_patch):
            if a != b:
                break
            agree += 1
        print(f"[quality ] first divergence at char {agree} of "
              f"{min(len(txt_stock), len(txt_patch))}", flush=True)
        assert agree >= 80, (
            f"outputs diverge at char {agree}: patched arm is likely "
            f"computing wrong attention. Result void; do not report a "
            f"speedup from this run.")

        calls = patch.CALLS["prefill"]
        assert calls >= 600, (
            f"only {calls} prefill hook calls — the patch did not bind "
            f"(expected ~640 = 64 chunks x 10 layers). Result void.")
        print(f"\nTTFT {t_stock:.1f}s -> {t_patch:.1f}s  "
              f"({t_stock / t_patch:.3f}x)  swap growth "
              f"{swap_mb() - sw0:+.0f} MB", flush=True)


if __name__ == "__main__":
    main()
