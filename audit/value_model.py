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
import json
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

# MLX's routed-expert matmul on the Neural-Accelerator path re-runs its
# whole K loop once per distinct expert inside a BM-row tile and keeps only
# that expert's slice (`affine_gather_qmm_rhs_nax`, quantized_nax.h). So
# useful arithmetic is min(1, rows_per_expert / BM), and rows per expert is
# a CALLER-side quantity: prefill_step * top_k / num_experts.
# Measured (telemetry/gather_qmm_sweep.csv), relative to the 87.2%-of-
# ceiling this shape reaches when runs are long: 0.06 / 0.12 / 0.24 / 0.48 /
# 0.89 / 0.97 / 1.00 at R = 4 / 8 / 16 / 32 / 64 / 128 / 256 — the law to
# within 0.02 over a 16x range.
BM_NAX = 64
MOE_SAT = 0.872                  # what the shape reaches once runs are long


def moe_eff(prefill_step, topk, n_experts):
    """Fraction of MOE_SAT that routed experts actually achieve."""
    if not n_experts:
        return 1.0
    R = prefill_step * topk / n_experts
    return MOE_SAT * min(1.0, R / BM_NAX)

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
            if hd:              # visible work: _prefill_s counts P^2, not 2P^2
                pref[hd] = float(r["pct_visible"]) / 100
    return sdpa, pref


SDPA_NOW, PREFILL_NOW = _measured()


def _cfg(path):
    with open(os.path.join(path, "config.json")) as f:
        c = json.load(f)
    if isinstance(c.get("text_config"), dict):
        m = dict(c)
        m.update(c["text_config"])
        return m
    return c


_DT = {"F32": 4, "F16": 2, "BF16": 2, "U32": 4, "I32": 4, "U8": 1, "I8": 1, "U16": 2}


def active_bytes_measured(model_path, k=None, E=None):
    """Per-token active weight bytes, READ from the model's tensor shapes.

    Derived from config this was wrong by 23%, because a config tells you
    the fields its author thought to expose and a checkpoint tells you what
    is actually there. Two things were missed that way, both invisible in
    config.json: 30 gated-delta-net layers whose five projections were
    counted as zero, and a vision tower that is resident but never touched
    by text inference.

    Returns (active_bytes, active_params, {component: bytes}).

    Both are needed and they are not interchangeable: decode is bandwidth
    bound so it wants BYTES, prefill is compute bound so it wants PARAMS.
    A 4-bit tensor stores 8 parameters per uint32, so conflating them is a
    1.8x error in whichever direction you got it wrong.
    """
    import struct
    tensors = {}
    for f in sorted(os.listdir(model_path)):
        if not f.endswith(".safetensors"):
            continue
        with open(os.path.join(model_path, f), "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        for name, v in hdr.items():
            if name == "__metadata__":
                continue
            sz = _DT[v["dtype"]]
            numel = 1
            for dim in v["shape"]:
                sz *= dim
                numel *= dim
            # a 4-bit quantised weight packs 8 parameters into each uint32
            nparam = numel * 8 if v["dtype"] == "U32" else numel
            tensors[name] = (sz, nparam)

    c = _cfg(model_path)
    k = k or c.get("num_experts_per_tok") or 1
    E = E or c.get("num_experts") or c.get("num_local_experts") or k
    comp = {}

    par = {}

    def add(key, n, np_=0):
        comp[key] = comp.get(key, 0) + n
        par[key] = par.get(key, 0) + np_

    for name, (sz, npar) in tensors.items():
        if "vision_tower" in name:
            add("vision (resident, never used by text)", sz, npar)
        elif "switch_mlp" in name or "experts" in name:
            add("routed experts", sz * k / E, npar * k / E)
        elif "linear_attn" in name:
            add("linear-attention layers", sz, npar)
        elif "self_attn" in name:
            add("full-attention layers", sz, npar)
        elif "shared_expert" in name:
            add("shared expert", sz, npar)
        elif "lm_head" in name:
            add("lm_head", sz, npar)
        elif "embed_tokens" in name:
            pass                       # a one-row gather, not a full read
        else:
            add("norms and gates", sz, npar)
    active = sum(v for kk, v in comp.items() if not kk.startswith("vision"))
    active_p = sum(v for kk, v in par.items() if not kk.startswith("vision"))
    return active, active_p, comp


def arch(layers, d, H, KVH, hd, E, k, ff, full_frac=1.0, vocab=151936,
         linear_p_per_layer=0, measured=None):
    """`linear_p_per_layer` is the parameter count of a non-attention
    sequence-mixing layer (gated delta net, Mamba, sliding conv). Counting
    those as zero made a hybrid's predicted time-to-first-token 3x
    optimistic. Prefer `measured_active_gb` from active_bytes_measured()
    whenever the checkpoint exists."""
    n_full = max(1, round(layers * full_frac))
    attn_p = n_full * (d * H * hd + 2 * d * KVH * hd + H * hd * d)
    lin_p = (layers - n_full) * linear_p_per_layer
    moe_p = layers * k * 3 * d * ff
    if measured is None:
        active_p = (attn_p + lin_p + moe_p) / 1e9
        wbytes = (attn_p + lin_p + moe_p + vocab * d) * BPP
    else:
        wbytes, active_p = measured[0], measured[1] / 1e9
    return dict(layers=layers, d=d, H=H, KVH=KVH, hd=hd, n_full=n_full,
                k=k, ff=ff, weight_bytes=wbytes, active_b=active_p,
                # routed-expert params are priced separately: they run
                # through a kernel whose efficiency depends on the caller's
                # chunk size, not on the op's own shape. See moe_eff.
                routed_b=moe_p / 1e9, E=E)


def kv_bytes(a, ctx):
    return a["n_full"] * 2 * a["KVH"] * a["hd"] * ctx * 2


def _prefill_s(a, prompt, e_pref, prefill_step):
    """Prefill seconds, splitting routed experts out of the GEMM term.

    They are separate because their efficiency is set by rows-per-expert,
    which the serving loop's chunk size controls, and lumping them into one
    EFF_GEMM hid 13s of a 26s unexplained residual.
    """
    e_moe = moe_eff(prefill_step, a["k"], a.get("E"))
    routed = 2 * a.get("routed_b", 0.0) * 1e9 * prompt
    other = 2 * (a["active_b"] - a.get("routed_b", 0.0)) * 1e9 * prompt
    # causal self-attention over the whole prompt: 2*layers*H*hd*P^2
    attn = 2 * a["n_full"] * a["H"] * a["hd"] * prompt * prompt
    return (other / (T16 * 1e12 * EFF_GEMM)
            + routed / (T16 * 1e12 * e_moe)
            + attn / (T16 * 1e12 * e_pref))


def turn_s(a, ctx, prompt, gen, after, only=None, prefill_after=None,
           prefill_step=512):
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
    return _prefill_s(a, prompt, e_pref, prefill_step) + gen * per_tok


def speedup(a, ctx=32768, prompt=32768, gen=500, **kw):
    return (turn_s(a, ctx, prompt, gen, False)
            / turn_s(a, ctx, prompt, gen, True, **kw))


def validate(a, ctx, measured_ttft_s, measured_decode_tps, prefill_step=512):
    """Compare the model against a measured run. Nothing here is trustworthy
    until this closes. Decode closed at 4%; prefill left 54% unexplained
    until routed experts were priced at the chunk size actually used, which
    took the residual to 19%. Returns (report_lines, unexplained_fraction)."""
    kv = kv_bytes(a, ctx)
    dec = 1.0 / (FIXED_NOW + a["weight_bytes"] / (BW * 1e9 * EFF_W)
                 + kv / (BW * 1e9 * SDPA_NOW[a["hd"]]))
    e_moe = moe_eff(prefill_step, a["k"], a.get("E"))
    routed = 2 * a.get("routed_b", 0.0) * 1e9 * ctx / (T16 * 1e12 * e_moe)
    other = (2 * (a["active_b"] - a.get("routed_b", 0.0)) * 1e9 * ctx
             / (T16 * 1e12 * EFF_GEMM))
    attn = (2 * a["n_full"] * a["H"] * a["hd"] * ctx * ctx
            / (T16 * 1e12 * PREFILL_NOW[a["hd"]]))
    pred = routed + other + attn
    unexplained = measured_ttft_s - pred
    R = prefill_step * a["k"] / a["E"] if a.get("E") else 0
    return ([f"decode {dec:.1f} predicted vs {measured_decode_tps:.1f} measured "
             f"({100*(dec/measured_decode_tps-1):+.0f}%)",
             f"TTFT   {pred:.1f}s predicted vs {measured_ttft_s:.1f}s measured "
             f"({100*(pred/measured_ttft_s-1):+.0f}%)",
             f"       routed experts {routed:.1f}s (chunk {prefill_step} -> "
             f"{R:.0f} rows/expert, {100*e_moe:.0f}% of ceiling)",
             f"       other GEMM {other:.1f}s + attention {attn:.1f}s, "
             f"UNEXPLAINED {unexplained:.1f}s"],
            max(0.0, unexplained) / measured_ttft_s)


# Measured, harness/sustained.py, telemetry/sustained.jsonl. TTFT is the
# WARM figure at prefill_step=512: the same config reads 70.2s cold, and
# validating against the cold number credits 12s of kernel compilation to
# the model's residual. Decode is the 400-token sustained run.
MEASURED = {"Qwen3.6-35B (hd=256, hybrid)": dict(
    ctx=32768, ttft_s=58.1, decode_tps=37.1, prefill_step=512)}

REAL = {
    "Coder-30B (hd=128, full attn)": arch(48, 2048, 32, 4, 128, 128, 8, 768),
    "Qwen3.6-35B (hd=256, hybrid)": arch(
        40, 2048, 16, 2, 256, 256, 8, 512, full_frac=0.25,
        measured=active_bytes_measured(
            os.path.expanduser("~/models/qwen3.6-35b-mlx-4bit"))[:2]),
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

    print("\nvalidation against measured runs:")
    for name, m in MEASURED.items():
        lines, frac = validate(REAL[name], m["ctx"], m["ttft_s"],
                               m["decode_tps"], m.get("prefill_step", 512))
        print(f"  {name}")
        for ln in lines:
            print(f"    {ln}")
        if frac > 0.15:
            print(f"    !! {100*frac:.0f}% of prefill time is not modelled. TTFT "
                  f"predictions for this architecture are NOT usable.")
            print(f"    !! Attention is at most {100*(1-frac):.0f}% of its TTFT, so "
                  f"fixing it is bounded well below what the model claims.")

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
