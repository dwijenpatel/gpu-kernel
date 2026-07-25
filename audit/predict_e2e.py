"""Amdahl bridge: op-level %-of-roofline -> predicted E2E decode speedup.

Why this exists (2026-07-24): audit v2 gave an honest per-op headroom
map (`telemetry/audit2.csv`) and correctly picked sdpa decode as the
one op with a double-digit gap. What it could NOT say is how much of
that gap survives end-to-end — because E2E speedup is weighted by each
op's share of per-token BYTE TRAFFIC, and the ops we already banked
(MoE FFN, attn projections, ~90% of peak) dominate that traffic at
short context while KV dominates only at long context.

Measured after the fact on Qwen3-Coder-30B: a 36-point op-level gap in
sdpa produced 1.03x E2E, because the whole decode step was already at
91% of the machine's measured peak read bandwidth. This module makes
that prediction available BEFORE spending a campaign.

Run:  uv run python -m audit.predict_e2e
"""

import json
import os

from harness.device import profile as _profile

PEAK_BW = _profile()["peak_bw_gbs"]   # measured on THIS device, not the spec figure
BPW_Q4 = 4.5 / 8


def _cfg(path):
    with open(os.path.join(path, "config.json")) as f:
        c = json.load(f)
    if isinstance(c.get("text_config"), dict):
        m = dict(c)
        m.update(c["text_config"])
        return m
    return c


def _weights_gb(path):
    return sum(os.path.getsize(os.path.join(path, f))
               for f in os.listdir(path)
               if f.endswith((".safetensors", ".gguf", ".npz"))) / 1e9


def active_weight_gb(c, path):
    """Weight bytes read per decode token: attn projections + routed
    experts + lm_head. Non-active expert weights are resident but never
    touched, so they must NOT be counted (this is the mistake that makes
    naive MBU numbers look terrible for MoE)."""
    L = c["num_hidden_layers"]
    d = c["hidden_size"]
    H, KVH = c["num_attention_heads"], c["num_key_value_heads"]
    hd = c.get("head_dim") or d // H
    ff = c.get("moe_intermediate_size") or c.get("intermediate_size")
    k = c.get("num_experts_per_tok") or 1
    attn = d * H * hd + 2 * d * KVH * hd + H * hd * d
    moe = k * 3 * d * ff
    lm = c.get("vocab_size", 0) * d
    return (L * (attn + moe) + lm) * BPW_Q4 / 1e9


def kv_gb(c, ctx):
    L = c["num_hidden_layers"]
    KVH = c["num_key_value_heads"]
    hd = c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]
    interval = c.get("full_attention_interval")
    full = L // interval if interval else L
    return full * 2 * KVH * hd * ctx * 2 / 1e9


def predict(path, ctx, eff_weight, eff_sdpa_now, eff_sdpa_new):
    """Predicted E2E decode speedup from improving ONLY the sdpa path."""
    c = _cfg(path)
    W, KV = active_weight_gb(c, path), kv_gb(c, ctx)
    t_w = W / (PEAK_BW * eff_weight)
    t_now = t_w + KV / (PEAK_BW * eff_sdpa_now)
    t_new = t_w + KV / (PEAK_BW * eff_sdpa_new)
    return dict(weight_gb=W, kv_gb=KV, kv_share=KV / (W + KV),
                ceiling=t_now / (t_w + KV / PEAK_BW),   # perfect sdpa
                predicted=t_now / t_new)


def backsolve_sdpa_eff(path, ctx, tok_s, eff_weight):
    """Infer MLX's achieved sdpa efficiency from a measured E2E decode
    rate. Used to fill shapes the chain audit never covered (hd=128)."""
    c = _cfg(path)
    W, KV = active_weight_gb(c, path), kv_gb(c, ctx)
    t_total = 1.0 / tok_s
    t_attn = t_total - W / (PEAK_BW * eff_weight)
    return KV / t_attn / PEAK_BW if t_attn > 0 else float("nan")


EFF_W = 0.90                # attn_proj + moe_ffn chain audit, ~90% of peak
EFF_CHAMP = 0.878           # campaign-#2 champion, 105.7 GB/s on hd=256

# Per-shape MLX sdpa efficiency. hd=256 is MEASURED (audit2 chain audit).
# hd=128 was never in audit/shapes.py, so it is INFERRED from the one E2E
# datapoint we have — and it is wildly different, which is the whole point:
# MLX's sdpa is shape-dependent, so a champion tuned at hd=256 has nothing
# to win at hd=128. Treat inferred values as provisional until measured.
MODELS = {
    # 84.4% is now MEASURED: audit v3's controlled sweep at H=32/KVH=4/hd=128/
    # L=32768 is exactly this model's shape (telemetry/audit3.csv, 2026-07-24).
    # It replaces the 91.8% back-solved from a single E2E datapoint. The 7-point
    # gap is the cost of inference-from-E2E: that route had to assume a 90%
    # weight path and absorbed every other error into the one free variable.
    "coder30b (hd=128, 48/48 full-attn)": dict(
        path="/Users/dwijen/models/qwen3-coder-30b-mlx-4bit",
        eff_sdpa=0.844, source="measured (audit3 sweep)", e2e=(32768, 22.29, 1.029)),
    "qwen35b  (hd=256, 10/40 full-attn)": dict(
        path="/Users/dwijen/models/qwen3.6-35b-mlx-4bit",
        eff_sdpa=0.638, source="measured (audit2)", e2e=None),
}

if __name__ == "__main__":
    print(f"peak {PEAK_BW} GB/s | weight path {EFF_W:.0%} | "
          f"champion sdpa {EFF_CHAMP:.1%}\n")
    for name, m in MODELS.items():
        eff = m["eff_sdpa"]
        if eff is None:
            ctx, tok_s, _ = m["e2e"]
            eff = backsolve_sdpa_eff(m["path"], ctx, tok_s, EFF_W)
        print(f"{name}: MLX sdpa eff = {eff:.1%}  [{m['source']}]")
        print("%9s %8s %8s %9s %9s %9s" % (
            "ctx", "W GB", "KV GB", "KV share", "predicted", "ceiling"))
        for ctx in (4096, 16384, 32768):
            r = predict(m["path"], ctx, EFF_W, eff, max(eff, EFF_CHAMP))
            print("%9d %8.2f %8.2f %8.1f%% %8.3fx %8.3fx" % (
                ctx, r["weight_gb"], r["kv_gb"], 100 * r["kv_share"],
                r["predicted"], r["ceiling"]))
        if m["e2e"]:
            ctx, _, measured = m["e2e"]
            pred = predict(m["path"], ctx, EFF_W, eff,
                           max(eff, EFF_CHAMP))["predicted"]
            print(f"  VALIDATION ctx={ctx}: predicted {pred:.3f}x vs "
                  f"MEASURED {measured:.3f}x")
        print()
    print("ceiling = a PERFECT (100%-of-peak) attention kernel. When "
          "ceiling is near 1.0x, no attention kernel can pay off.")
