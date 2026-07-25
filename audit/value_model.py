"""What would our kernel fixes be WORTH, per model architecture?

The inverse of the pothole map. `audit/op_sweep.py` says where MLX is
slow; `audit/predict_e2e.py` says what fixing one op buys on one model.
This asks the design question: assuming the fixes land and reach
near-roofline, which ARCHITECTURE gains most — and which of the fixes
actually earns the gain?

Answering it reordered the project. Attribution on the best-case
architecture (2026-07-24):

    prefill attention alone   1.74x
    decode attention alone    1.06x
    small-op fusion alone     1.02x
    all three                 2.02x

i.e. prefill attention is ~90% of the achievable prize, and campaign
#2's decode-attention work — the project's headline result — is worth
1.06x even in the case most favourable to it. Optimising the op with
the biggest %roofline gap is not the same as optimising the op that
costs the most time, and only this model distinguishes them.

Efficiencies are READ FROM MEASUREMENT (telemetry/audit3.csv), never
typed in, so the model re-derives itself when the audit is re-run on
new hardware. Ceilings come from the device profile.

    uv run python -m audit.value_model
"""

import csv
import os

from harness.device import profile as _profile

_P = _profile()
BW, T16 = _P["peak_bw_gbs"], _P["peak_tflops_fp16"]
BPP = 0.5625                     # bytes/param at 4-bit + group-64 scales

# Target efficiencies if the campaigns succeed. The user's framing:
# "within a few percentage points of the roofline".
SDPA_AFTER, PREFILL_AFTER, EFF_W, EFF_GEMM = 0.95, 0.90, 0.90, 0.85

# Per-token fixed cost: measured 4.02 ms, of which audit v3 attributes
# 3.00 ms to launch-bound small ops. Fusing them is the "after" case.
FIXED_NOW, FIXED_AFTER = 4.02e-3, 1.00e-3

_CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "telemetry", "audit3.csv")


def _measured():
    """MLX's achieved efficiency by head_dim, from the audit v3 sweep.

    Decode comes from the CONTROLLED sweep (H/KVH/L fixed, hd varied),
    which is the only place hd is not confounded with head count.
    Prefill comes from the per-model probes, so its hd coverage is
    whatever the model table happens to contain.
    """
    sdpa, pref = {}, {}
    if not os.path.exists(_CSV):
        raise SystemExit(f"{_CSV} missing — run: uv run python -m audit.op_sweep")
    for r in csv.DictReader(open(_CSV)):
        p = float(r["pct_roof"]) / 100 if r.get("pct_roof") else 0.0
        if r["model"].startswith("sweep_") and r["probe"].endswith("_L32768"):
            sdpa[int(r["probe"].split("hd")[1].split("_")[0])] = p
        if r["probe"] == "prefill_attn_M2048_L32768":
            hd = {"coder30b": 128, "qwen35b": 256, "gptoss20b": 64}.get(r["model"])
            if hd:
                pref[hd] = p
    return sdpa, pref


SDPA_NOW, PREFILL_NOW = _measured()


def arch(layers, d, H, KVH, hd, E, k, ff, full_frac=1.0, vocab=151936):
    n_full = max(1, round(layers * full_frac))
    attn_p = n_full * (d * H * hd + 2 * d * KVH * hd + H * hd * d)
    moe_p = layers * k * 3 * d * ff
    return dict(layers=layers, d=d, H=H, KVH=KVH, hd=hd, n_full=n_full,
                k=k, ff=ff, weight_bytes=(attn_p + moe_p + vocab * d) * BPP,
                active_b=(attn_p + moe_p) / 1e9)


def kv_bytes(a, ctx):
    return a["n_full"] * 2 * a["KVH"] * a["hd"] * ctx * 2


def turn_s(a, ctx, prompt, gen, after, only=None, prefill_after=None):
    """Seconds for one turn: prefill `prompt` tokens, decode `gen`.

    `only` restricts which fix is active, which is what makes the
    attribution meaningful — each fix measured against the same
    baseline rather than as an increment on the others.
    """
    on = lambda f: after and only in (None, f)          # noqa: E731
    e_sdpa = SDPA_AFTER if on("decode_attn") else SDPA_NOW[a["hd"]]
    e_pref = ((prefill_after or PREFILL_AFTER) if on("prefill_attn")
              else PREFILL_NOW[a["hd"]])
    fixed = FIXED_AFTER if on("fusion") else FIXED_NOW

    per_tok = (fixed + a["weight_bytes"] / (BW * 1e9 * EFF_W)
               + kv_bytes(a, ctx) / (BW * 1e9 * e_sdpa))
    gemm = 2 * a["active_b"] * 1e9 * prompt
    # causal self-attention over the whole prompt: 2*layers*H*hd*P^2
    attn = 2 * a["n_full"] * a["H"] * a["hd"] * prompt * prompt
    prefill = gemm / (T16 * 1e12 * EFF_GEMM) + attn / (T16 * 1e12 * e_pref)
    return prefill + gen * per_tok


def speedup(a, ctx=32768, prompt=32768, gen=500, **kw):
    return (turn_s(a, ctx, prompt, gen, False)
            / turn_s(a, ctx, prompt, gen, True, **kw))


REAL = {
    "Coder-30B (hd=128, full attn)": arch(48, 2048, 32, 4, 128, 128, 8, 768),
    "Qwen3.6-35B (hd=256, hybrid)": arch(40, 2048, 16, 2, 256, 256, 8, 512,
                                         full_frac=0.25),
    "  ...de-hybridised": arch(40, 2048, 16, 2, 256, 256, 8, 512),
    "gpt-oss-20b-ish (hd=64)": arch(24, 2880, 64, 8, 64, 32, 4, 2880,
                                    full_frac=0.5),
    "IDEAL beneficiary": arch(32, 2048, 32, 2, 256, 256, 8, 256),
}

if __name__ == "__main__":
    print(f"measured now: sdpa {({k: round(v,3) for k,v in sorted(SDPA_NOW.items())})}")
    print(f"              prefill {({k: round(v,3) for k,v in sorted(PREFILL_NOW.items())})}\n")
    print(f"{'architecture':<32} {'hd':>4} {'full':>7} {'actB':>6} {'agentic':>9}")
    print("-" * 64)
    for name, a in REAL.items():
        print(f"{name:<32} {a['hd']:>4} {a['n_full']:>3}/{a['layers']:<3} "
              f"{a['active_b']:>6.2f} {speedup(a):>8.2f}x")

    a = REAL["IDEAL beneficiary"]
    print("\nattribution on the ideal beneficiary (each fix ALONE):")
    for f in ("prefill_attn", "decode_attn", "fusion"):
        print(f"   {f:<14} {speedup(a, only=f):.2f}x")
    print(f"   {'all three':<14} {speedup(a):.2f}x")

    print("\nrobustness — the load-bearing assumption is prefill reaching 90%:")
    for pa in (0.5, 0.6, 0.7, 0.8, 0.9):
        print(f"   prefill {100*PREFILL_NOW[256]:.0f}% -> {100*pa:.0f}%: "
              f"{speedup(a, prefill_after=pa):.2f}x")

    print("\ncontext dependence (ideal beneficiary):")
    for c in (4096, 16384, 32768, 131072):
        print(f"   ctx {c//1024:>3}k: {speedup(a, ctx=c, prompt=c):.2f}x")
