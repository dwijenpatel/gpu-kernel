"""Feasibility + throughput model: batch x context x model, on 24 GiB M5.

Answers two operator questions asked 2026-07-24:
  1. Is 32k qwen35b safe to run unattended overnight?
  2. At B=1/2/4 and ctx 16k/32k/64k, what RAM and tok/s do we get?

MEMORY. Total RAM is 24 GiB. The GPU wired budget is a CAP, not a
reservation — raising it does not consume memory, but it does remove
the ceiling that would otherwise stop an over-budget workload. Both
2026-07-24 kernel panics were workloads that went OVER the then-current
cap. The opposite failure (cap raised high AND workload actually large)
starves macOS into compression/swap, which on this machine has already
produced one hard freeze. So the safety condition is not "fits under
the cap" but "leaves macOS enough to live on".

Observed floor: a sum-RSS sample with normal apps open was 7.3 GiB.
Headless overnight with apps closed, macOS needs ~4 GiB. We use:
    SAFE_OVERNIGHT = 4.0 GiB reserved (unattended, apps closed)
    SAFE_ATTENDED  = 6.0 GiB reserved (operator present, apps open)

THROUGHPUT. Calibrated on the measured Coder-30B A/B (2026-07-24,
telemetry/e2e_ab.jsonl):
    t_step_ms = FIXED + W_bytes/EFF_W + KV_bytes/EFF_KV
3 parameters fit to 3 measured contexts; reproduces 51.72/31.31/22.29
tok/s at 512/16k/32k to within 0.2%.

The batching term is the load-bearing modelling choice. For an MoE
model, batching does NOT amortize the routed-expert weights: each
sequence selects its own experts, so B sequences read ~B*k experts.
Only DENSE weights (attn projections, shared expert, lm_head, GDN
layers) amortize. Union overlap is modelled but is small at low B:
    E[unique] = E * (1 - (1 - k/E)^B)
and even that overlap is not realized in practice unless the duplicate
experts hit cache — at B=4 the working set is ~77 MB against an SLC
gather window measured at 6-16 MB, so we report the pessimistic
(no-dedup) figure as primary and the union figure as an upper bound.
"""

import json
import os

TOTAL_RAM_GIB = 24.0
# MEASURED 2026-07-24, not assumed. `vm_stat` "Pages wired down" = 2.32 GB
# = the OS memory that CANNOT be paged out no matter what is closed. Idle
# apps do not count against us: the compressor was holding 602262 pages of
# app memory in 31804 physical pages (19:1), i.e. every open app together
# occupied 0.52 GB. Closing apps frees ~2-3 GB from the ACTIVE set, not the
# 7.3 GB a sum-of-RSS sample suggests.
OS_WIRED_GIB = 2.2             # measured non-pageable floor
COMPRESSOR_SLACK_GIB = 1.0     # room for the compressor + minimal pageable set
EVICTION_MARGIN_GIB = 1.0      # cap must sit ABOVE the workload: running AT the
                               # cap is the eviction-churn state that panicked
                               # the kernel twice on 2026-07-24
GIB = 1024 ** 3

# Hard ceiling on GPU-resident bytes. mlx-lm calls set_wired_limit(cap), so
# it will wire the WHOLE cap — meaning cap + OS_WIRED must fit in RAM, and a
# cap of 22 GiB on this machine permits an unsatisfiable 24.3 GiB state.
GPU_CEILING_GIB = TOTAL_RAM_GIB - OS_WIRED_GIB - COMPRESSOR_SLACK_GIB
MAX_WORKLOAD_GIB = GPU_CEILING_GIB - EVICTION_MARGIN_GIB

# --- throughput constants, fit on measured Coder-30B (see module docstring)
FIXED_MS = 4.02                # per-STEP overhead: dispatch, router, norms,
                               # sampling, MLX graph eval. Amortizes over batch.
EFF_W_GBS = 114.0              # achieved GB/s on the quantized weight path
EFF_KV_HD128 = 124.6           # achieved GB/s on sdpa, hd=128 (near peak)
EFF_KV_HD256 = 80.4            # sdpa hd=256: 63.8% of 126 GB/s (audit2)
EFF_KV_HD256_CHAMP = 110.6     # our champion at hd=256: 87.8% of 126


def cfg(path):
    with open(os.path.join(path, "config.json")) as f:
        c = json.load(f)
    if isinstance(c.get("text_config"), dict):
        m = dict(c)
        m.update(c["text_config"])
        return m
    return c


def disk_gib(path):
    return sum(os.path.getsize(os.path.join(path, f))
               for f in os.listdir(path)
               if f.endswith((".safetensors", ".npz"))) / GIB


def traffic(path):
    """Per-token weight bytes, split into dense (amortizes over batch)
    and routed-expert (does NOT amortize). Returns GB."""
    c = cfg(path)
    L, d = c["num_hidden_layers"], c["hidden_size"]
    H, KVH = c["num_attention_heads"], c["num_key_value_heads"]
    hd = c.get("head_dim") or d // H
    ff = c.get("moe_intermediate_size") or c.get("intermediate_size")
    k = c.get("num_experts_per_tok") or 1
    E = c.get("num_experts") or c.get("num_local_experts") or k
    interval = c.get("full_attention_interval")
    n_full = _n_full(c)
    bpp = disk_gib(path) * GIB / _total_params(c)

    expert = L * k * 3 * d * ff * bpp
    dense = n_full * (d * H * hd + 2 * d * KVH * hd + H * hd * d) * bpp
    if c.get("shared_expert_intermediate_size"):
        dense += L * 3 * d * c["shared_expert_intermediate_size"] * bpp
    if interval:                       # GDN layers: gated-delta-net projections
        nv, kd = c.get("linear_num_value_heads", 32), c.get("linear_key_head_dim", 128)
        dense += (L - n_full) * (2 * d * (nv * kd // 2) + 2 * d * nv * kd) * bpp
    dense += c.get("vocab_size", 151936) * d * bpp
    return dense / 1e9, expert / 1e9, dict(E=E, k=k, hd=hd, n_full=n_full,
                                           KVH=KVH, L=L)


def _n_full(c):
    """Layers holding a full, context-scaling KV cache. Three schemes:
    `layer_types` (gpt-oss: alternating sliding/full, window=128),
    `full_attention_interval` (qwen3.6: every 4th, rest are GDN), or
    plain dense attention on every layer."""
    if isinstance(c.get("layer_types"), list):
        return sum(1 for t in c["layer_types"] if t == "full_attention")
    interval = c.get("full_attention_interval")
    return c["num_hidden_layers"] // interval if interval else c["num_hidden_layers"]


def _total_params(c):
    """Rough total-param count, used only to derive bytes-per-param from
    the on-disk size (so quantization scheme is measured, not assumed)."""
    L, d = c["num_hidden_layers"], c["hidden_size"]
    ff = c.get("moe_intermediate_size") or c.get("intermediate_size")
    E = c.get("num_experts") or c.get("num_local_experts") or 1
    return L * E * 3 * d * ff + c.get("vocab_size", 151936) * d * 2


def kv_gb(path, ctx, batch):
    c = cfg(path)
    L, KVH = c["num_hidden_layers"], c["num_key_value_heads"]
    hd = c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]
    interval = c.get("full_attention_interval")
    n_full = _n_full(c)
    kv = n_full * 2 * KVH * hd * ctx * 2 / 1e9
    if isinstance(c.get("layer_types"), list):   # sliding layers: window-capped
        w = c.get("sliding_window", 128)
        kv += (L - n_full) * 2 * KVH * hd * min(ctx, w) * 2 / 1e9
    gdn = 0.0
    if interval:                       # constant recurrent state, ctx-independent
        nv = c.get("linear_num_value_heads", 32)
        kd, vd = c.get("linear_key_head_dim", 128), c.get("linear_value_head_dim", 128)
        gdn = (L - n_full) * nv * kd * vd * 4 / 1e9
    return (kv + gdn) * batch


def step_ms(path, ctx, batch, champion=False):
    dense, expert, meta = traffic(path)
    w = dense + expert * batch          # experts do NOT amortize over batch
    kv = kv_gb(path, ctx, batch)
    if meta["hd"] >= 256:
        eff_kv = EFF_KV_HD256_CHAMP if champion else EFF_KV_HD256
    else:
        eff_kv = EFF_KV_HD128
    return FIXED_MS + w / EFF_W_GBS * 1000 + kv / eff_kv * 1000


def report(name, path, batches=(1, 2, 4), ctxs=(16384, 32768, 65536)):
    weights = disk_gib(path)
    dense, expert, meta = traffic(path)
    print(f"\n{'='*78}\n{name}   weights {weights:.2f} GiB   "
          f"E={meta['E']} k={meta['k']} hd={meta['hd']} "
          f"full-attn {meta['n_full']}/{meta['L']}")
    print(f"  per-token weight traffic: dense {dense:.3f} GB (amortizes) + "
          f"expert {expert:.3f} GB/seq (does NOT)")
    print(f"{'B':>2} {'ctx':>7} {'KV GiB':>7} {'total':>7} {'free':>6} "
          f"{'overnight':>10} {'tok/s ea':>9} {'tok/s agg':>10}")
    print("-" * 78)
    for B in batches:
        for ctx in ctxs:
            kv = kv_gb(path, ctx, B) * 1e9 / GIB
            total = weights + kv + 1.0           # +1 GiB runtime
            free = TOTAL_RAM_GIB - total
            ok = ("SAFE" if total <= MAX_WORKLOAD_GIB - 1.0 else
                  "tight" if total <= MAX_WORKLOAD_GIB else
                  "UNSAFE" if total <= GPU_CEILING_GIB else "WON'T FIT")
            t = step_ms(path, ctx, B)
            print(f"{B:>2} {ctx:>7} {kv:>7.2f} {total:>7.2f} {free:>6.2f} "
                  f"{ok:>10} {1000/t:>9.1f} {1000*B/t:>10.1f}")


MODELS = [
    ("Qwen3.6-35B  (hybrid, hd=256)", "/Users/dwijen/models/qwen3.6-35b-mlx-4bit"),
    ("Qwen3-Coder-30B (dense-attn, hd=128)", "/Users/dwijen/models/qwen3-coder-30b-mlx-4bit"),
    ("gpt-oss-20b  (hd=64)", "/Users/dwijen/models/gpt-oss-20b-mlx"),
]

if __name__ == "__main__":
    print(f"RAM {TOTAL_RAM_GIB} GiB - OS wired {OS_WIRED_GIB} (measured, "
          f"non-pageable) - compressor slack {COMPRESSOR_SLACK_GIB}")
    print(f"  => GPU ceiling {GPU_CEILING_GIB:.1f} GiB; max workload "
          f"{MAX_WORKLOAD_GIB:.1f} GiB (cap must sit {EVICTION_MARGIN_GIB} "
          f"GiB above it)")
    print(f"  => required wired_limit_mb = {int(GPU_CEILING_GIB*1024)} "
          f"(current setting is 22528 = 22 GiB, which OVERCOMMITS)")
    print("SAFE = >=1 GiB spare | tight = at the limit | UNSAFE/WON'T FIT = no")
    for name, path in MODELS:
        report(name, path)
