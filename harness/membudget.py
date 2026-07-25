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


def _budget_bytes():
    import mlx.core as mx
    info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
    return info["max_recommended_working_set_size"]


def estimate(model_path, ctx, batch=1):
    """-> dict of GB figures; `over` is True when the run should not start."""
    c = _cfg(model_path)
    w = _weight_bytes(model_path) / 1e9
    kv = _kv_bytes(c, ctx) * batch / 1e9
    budget = _budget_bytes() / 1e9
    total = w + kv + RUNTIME_HEADROOM_GB
    return dict(weights_gb=w, kv_gb=kv, runtime_gb=RUNTIME_HEADROOM_GB,
                total_gb=total, budget_gb=budget, margin_gb=budget - total,
                over=total > budget, full_attn_layers=(
                    c.get("num_hidden_layers", 0) //
                    (c.get("full_attention_interval") or 1)))


def check(model_path, ctx, batch=1, force=False):
    """Refuse to start an over-budget run. Returns the estimate."""
    e = estimate(model_path, ctx, batch)
    tag = ("OVER BUDGET" if e["over"] else "ok")
    msg = (f"[membudget] {os.path.basename(model_path)} ctx={ctx} batch={batch}: "
           f"weights {e['weights_gb']:.2f} + KV {e['kv_gb']:.2f} + runtime "
           f"{e['runtime_gb']:.2f} = {e['total_gb']:.2f} GB vs budget "
           f"{e['budget_gb']:.2f} GB (margin {e['margin_gb']:+.2f} GB) — {tag}")
    print(msg)
    if e["over"] and not force:
        raise SystemExit(
            msg + "\nRefusing to run: over-budget working sets caused both "
            "2026-07-24 kernel panics. Raise iogpu.wired_limit_mb, lower "
            "--ctx, or pass --force.")
    return e


if __name__ == "__main__":
    import sys
    path = sys.argv[1]
    for ctx in [int(x) for x in (sys.argv[2:] or [512, 4096, 16384, 32768])]:
        e = estimate(path, ctx)
        print(f"ctx={ctx:>6} total {e['total_gb']:6.2f} GB  budget "
              f"{e['budget_gb']:.2f}  margin {e['margin_gb']:+6.2f}  "
              f"{'OVER' if e['over'] else 'ok'}")
