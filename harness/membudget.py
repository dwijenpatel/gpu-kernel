"""GPU wired-memory budget preflight.

Why (2026-07-24, TWO IOGPU kernel panics, `completeMemory() prepare
count underflow` @IOGPUMemory.cpp:550): both panicking runs had a
working set OVER the GPU wired budget; every run under it was clean.
Exceeding the budget forces Metal buffer eviction/re-wire churn, which
trips a refcount race in Apple's driver and panics the kernel. The
driver bug is Apple's — staying under budget is ours.

Decisive evidence that it is memory and not our kernels: panic #3 ran
on a model family the patch layer never bound, i.e. pure stock mlx-lm.

Budget source is `mx.device_info()["max_recommended_working_set_size"]`,
which tracks `sysctl iogpu.wired_limit_mb` — MLX itself refuses
allocations against this number, so it is the authoritative one.

Usage:
    from harness.membudget import estimate, check
    check(model_path, ctx=32768)          # raises SystemExit if over
"""

import json
import os

RUNTIME_HEADROOM_GB = 1.0     # activations, graph, tokenizer, scratch
KV_BYTES_PER_ELEM = 2         # mlx-lm keeps KV in the model dtype (fp16/bf16)

# Fitting under the GPU cap is NECESSARY BUT NOT SUFFICIENT. The cap is a
# ceiling on GPU allocation, not a promise that the rest of the system can
# live on what remains. Going OVER the cap panicked the kernel twice on
# 2026-07-24; starving macOS underneath a generous cap is the OTHER failure
# mode, and it produced the 2026-07-23 hard freeze. So we check both.
SYSTEM_RESERVE_GB = 4.3       # ~4.0 GiB: macOS floor, apps closed, headless
SYSTEM_RESERVE_ATTENDED_GB = 6.4   # ~6.0 GiB: operator present, apps open

# A predicted peak that merely FITS is not safe. On 2026-07-26 a run whose
# predicted peak was 20.9 GB against a 20.80 GB cap was launched anyway,
# because `mx.set_memory_limit` had been set and was assumed to catch it.
# It does not: it is a soft limit that pages once swap exists, so instead
# of an exception the machine thrashed (wired oscillating 16-22 GB, the
# compressor cycling 1.6-16.3 GB) until the kernel watchdog panicked and
# took the whole system down. Require real headroom, and refuse rather
# than attempt.
SAFETY_MARGIN_GB = 0.5

# MLX has no fused prefill attention kernel outside these head dims
# (`sdpa_full_self_attention_nax`), so everything else materialises the
# full score matrix: heads * chunk * ctx * 2 bytes, several live copies at
# once. The multiplier is FITTED, not assumed: 3.41 across six measured
# peaks at ctx=8192 (residuals <= 0.11 GiB), telemetry/sustained.jsonl.
# This term is what scales with prefill_step, which is exactly the
# parameter a chunk-size sweep varies -- and it was missing here while we
# swept it.
FUSED_HEAD_DIMS = (64, 128)
SCORE_MATRIX_COPIES = 3.41


def _cfg(model_path):
    """Load config.json, flattening the multimodal `text_config` wrapper
    (Qwen3.6-35B nests every text field under it)."""
    with open(os.path.join(model_path, "config.json")) as f:
        c = json.load(f)
    if isinstance(c.get("text_config"), dict):
        merged = dict(c)
        merged.update(c["text_config"])
        return merged
    return c


def _weight_bytes(model_path):
    total = 0
    for fn in os.listdir(model_path):
        if fn.endswith((".safetensors", ".gguf", ".npz")):
            total += os.path.getsize(os.path.join(model_path, fn))
    return total


def _kv_bytes(c, ctx):
    """Per-sequence KV bytes at `ctx` tokens.

    Hybrid models (`full_attention_interval`) only keep a full KV cache
    on every Nth layer; the rest carry a constant-size recurrent state,
    which is negligible here and deliberately not counted.
    """
    layers = c.get("num_hidden_layers") or 0
    kv_heads = c.get("num_key_value_heads") or c.get("num_attention_heads") or 0
    hd = c.get("head_dim")
    if not hd and c.get("hidden_size") and c.get("num_attention_heads"):
        hd = c["hidden_size"] // c["num_attention_heads"]
    interval = c.get("full_attention_interval")
    full_layers = layers // interval if interval else layers
    return full_layers * 2 * kv_heads * (hd or 0) * ctx * KV_BYTES_PER_ELEM


def _prefill_bytes(c, ctx, chunk):
    """Transient bytes held while prefilling one `chunk`-token step.

    Zero when a fused kernel exists for the head dim; otherwise the
    unfused fallback materialises the score matrix and this dominates.
    """
    if not chunk:
        return 0
    hd = c.get("head_dim")
    if not hd and c.get("hidden_size") and c.get("num_attention_heads"):
        hd = c["hidden_size"] // c["num_attention_heads"]
    if hd in FUSED_HEAD_DIMS:
        return 0
    heads = c.get("num_attention_heads") or 0
    return int(SCORE_MATRIX_COPIES * heads * chunk * ctx * 2)


def measured_peak(model_path, ctx, chunk):
    """Peak GiB actually observed for this (model, ctx, chunk), or None.

    Reads telemetry/sustained.jsonl. This is the PRIMARY input to the gate
    and the analytic estimate is only a fallback, because the analytic
    model is not trustworthy across contexts: fitting the prefill
    transient gives 3.41 score-matrix copies at ctx=8192 (6 points) and
    1.93 at ctx=32768 (2 points). Those cannot both be right, and choosing
    either one and extrapolating is precisely the move that took this
    machine down on 2026-07-26.

    Returns (peak_gib, kind) where kind is "exact" or "bracketed", or
    (None, "unmeasured") / (None, "extrapolation").
    """
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "telemetry", "sustained.jsonl")
    name = os.path.basename(model_path.rstrip("/"))
    seen = {}
    try:
        with open(path) as f:
            for line in f:
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                if d.get("model") != name or d.get("ctx") != ctx:
                    continue
                c, p = d.get("prefill_step"), d.get("peak_gib")
                if c and p:                      # keep the worst peak seen
                    seen[c] = max(seen.get(c, 0.0), p)
    except OSError:
        return None, "unmeasured"
    if not seen:
        return None, "unmeasured"
    if chunk in seen:
        return seen[chunk], "exact"
    if chunk > max(seen):
        return None, "extrapolation"
    lo = max(c for c in seen if c < chunk)
    hi = min(c for c in seen if c > chunk)
    f_ = (chunk - lo) / (hi - lo)
    return seen[lo] + f_ * (seen[hi] - seen[lo]), "bracketed"


def _budget_bytes():
    import mlx.core as mx
    info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
    return info["max_recommended_working_set_size"]


def _total_ram_gb():
    import subprocess
    return int(subprocess.run(["sysctl", "-n", "hw.memsize"],
                              capture_output=True, text=True).stdout) / 1e9


def estimate(model_path, ctx, batch=1, attended=True, chunk=None):
    """-> dict of GB figures. `over` = exceeds the GPU cap (panic risk);
    `tight` = fits but without SAFETY_MARGIN_GB of headroom (thrash risk);
    `starves` = fits the cap but leaves macOS too little (freeze risk)."""
    c = _cfg(model_path)
    w = _weight_bytes(model_path) / 1e9
    kv = _kv_bytes(c, ctx) * batch / 1e9
    pf = _prefill_bytes(c, ctx, chunk) * batch / 1e9
    budget = _budget_bytes() / 1e9
    ram = _total_ram_gb()
    reserve = SYSTEM_RESERVE_ATTENDED_GB if attended else SYSTEM_RESERVE_GB
    total = w + kv + pf + RUNTIME_HEADROOM_GB
    margin = budget - total
    return dict(weights_gb=w, kv_gb=kv, prefill_gb=pf, chunk=chunk,
                runtime_gb=RUNTIME_HEADROOM_GB,
                total_gb=total, budget_gb=budget, margin_gb=margin,
                ram_gb=ram, free_gb=ram - total, reserve_gb=reserve,
                over=total > budget, tight=0 <= margin < SAFETY_MARGIN_GB,
                starves=(ram - total) < reserve,
                full_attn_layers=(c.get("num_hidden_layers", 0) //
                                  (c.get("full_attention_interval") or 1)))


def check(model_path, ctx, batch=1, force=False, attended=True, chunk=None):
    """Refuse runs that exceed the GPU cap, sit too close to it, or starve
    macOS. Refusing is the point: there is no runtime guard behind this.
    `mx.set_memory_limit` is soft and pages instead of raising.

    Measurement beats arithmetic. When a peak has been observed for this
    (ctx, chunk) it decides; when the request is BEYOND every chunk ever
    measured at this context, the answer is refusal, not a prediction.
    """
    e = estimate(model_path, ctx, batch, attended, chunk)
    if chunk and batch == 1:
        peak, kind = measured_peak(model_path, ctx, chunk)
        cap_gib = e["budget_gb"] * 1e9 / (1024 ** 3)
        if kind == "extrapolation" and not force:
            raise SystemExit(
                f"[membudget] {os.path.basename(model_path)} ctx={ctx} "
                f"chunk={chunk}: NO MEASURED PEAK, and this chunk is larger "
                f"than any measured at this context.\nRefusing to run. "
                f"Extrapolating a memory prediction past the measured range "
                f"is what took this machine down on 2026-07-26 (chunk 1024 "
                f"at 32k, watchdog panic). Measure the next step up at a "
                f"SMALLER context first. (--force overrides.)")
        if peak is not None:
            margin = cap_gib - peak
            ok = margin >= SAFETY_MARGIN_GB
            print(f"[membudget] {os.path.basename(model_path)} ctx={ctx} "
                  f"chunk={chunk}: {kind} peak {peak:.2f} GiB | cap "
                  f"{cap_gib:.2f} GiB (margin {margin:+.2f}) — "
                  f"{'ok' if ok else 'TOO TIGHT'}")
            if not ok and not force:
                raise SystemExit(
                    f"Refusing to run: {kind} peak {peak:.2f} GiB leaves "
                    f"{margin:.2f} GiB under the {cap_gib:.2f} GiB cap, below "
                    f"the {SAFETY_MARGIN_GB:.2f} GiB required. Raise "
                    f"iogpu.wired_limit_mb (it RESETS TO DEFAULT ON REBOOT) "
                    f"or lower --prefill-step. (--force overrides.)")
            return e
    tag = ("OVER GPU BUDGET" if e["over"] else
           "TOO TIGHT" if e["tight"] else
           "STARVES macOS" if e["starves"] else "ok")
    pf = (f" + prefill {e['prefill_gb']:.2f} (chunk {e['chunk']})"
          if e["prefill_gb"] else "")
    msg = (f"[membudget] {os.path.basename(model_path)} ctx={ctx} batch={batch}: "
           f"weights {e['weights_gb']:.2f} + KV {e['kv_gb']:.2f}{pf} + runtime "
           f"{e['runtime_gb']:.2f} = {e['total_gb']:.2f} GB | GPU cap "
           f"{e['budget_gb']:.2f} (margin {e['margin_gb']:+.2f}) | leaves "
           f"{e['free_gb']:.2f} of {e['ram_gb']:.2f} GB RAM (need "
           f"{e['reserve_gb']:.2f}) — {tag}")
    print(msg)
    if (e["over"] or e["tight"] or e["starves"]) and not force:
        why = ("Over the GPU cap: this is what panicked the kernel twice on "
               "2026-07-24. Raise iogpu.wired_limit_mb or lower --ctx."
               if e["over"] else
               f"Fits, but with only {e['margin_gb']:.2f} GB of headroom "
               f"(need {SAFETY_MARGIN_GB:.2f}). A predicted peak this close "
               "to the cap took the whole machine down on 2026-07-26: the "
               "soft memory limit paged instead of raising, and the kernel "
               "watchdog panicked. Lower --prefill-step or --ctx."
               if e["tight"] else
               "Fits the GPU cap but leaves macOS too little to run on. A "
               "generous cap is not permission to consume it — memory "
               "starvation froze this machine on 2026-07-23. Lower --ctx, "
               "lower batch, or use a smaller model.")
        raise SystemExit(msg + "\nRefusing to run. " + why + " (--force overrides.)")
    return e


if __name__ == "__main__":
    import sys
    path = sys.argv[1]
    for ctx in [int(x) for x in (sys.argv[2:] or [512, 4096, 16384, 32768])]:
        e = estimate(path, ctx)
        print(f"ctx={ctx:>6} total {e['total_gb']:6.2f} GB  budget "
              f"{e['budget_gb']:.2f}  margin {e['margin_gb']:+6.2f}  "
              f"{'OVER' if e['over'] else 'ok'}")
