"""Product tensor shapes, extracted from the actual GGUF files' metadata
(2026-07-22). These are the shapes kernels must be fast at — the audit
and later the search suite both draw from here.

Per token decode, MoE FFN = for each of `used` experts: gate/up
(d -> ff) x2 + down (ff -> d). Attention projs: q (d -> heads*k),
kv (d -> kv_heads*k) x2, o (heads*k -> d).
"""

MODELS = {
    "qwen35b": dict(layers=40, d=2048, experts=256, used=8, ff=512,
                    heads=16, kv_heads=2, hd=256, vocab=151936),
    "coder80b": dict(layers=48, d=2048, experts=512, used=10, ff=512,
                     heads=16, kv_heads=2, hd=256, vocab=151936),
    "gptoss20b": dict(layers=24, d=2880, experts=32, used=4, ff=2880,
                      heads=64, kv_heads=8, hd=64, vocab=201088),
    # hd=128. Added 2026-07-24: the table covered only hd=256 and hd=64,
    # so the shape we actually productized against was never audited and
    # its sdpa efficiency had to be INFERRED from one E2E datapoint
    # (91.8%, vs 63.8% at hd=256). Never productize an unaudited shape.
    "coder30b": dict(layers=48, d=2048, experts=128, used=8, ff=768,
                     heads=32, kv_heads=4, hd=128, vocab=151936),
}

BPW_Q4 = 4.5 / 8            # bytes/param, 4-bit + group-64 scales

# Roofline ceilings come from the CURRENT machine's measured profile, not
# from constants baked in for one laptop. Every %roofline number in this
# repo is relative to these, so a stale or borrowed value silently
# rescales the entire opportunity map. See telemetry/devices/README.md.
from harness.device import profile as _profile   # noqa: E402

_P = _profile()
PEAK_BW = _P["peak_bw_gbs"]         # GB/s, sustained large-working-set read
PEAK_T16 = _P["peak_tflops_fp16"]   # TFLOPS, fp16 Neural-Accelerator path
PEAK_T8 = _P["peak_tflops_int8"]    # TFLOPS, i8xi8->i32 NA path
GPU_CORES = _P["gpu_cores"]         # scales kernel grid sizing across tiers

def expert_gemv_shapes(m):
    """(out, in) weight shapes of one expert's three matmuls."""
    return [(m["ff"], m["d"]), (m["ff"], m["d"]), (m["d"], m["ff"])]

def attn_proj_shapes(m):
    qk = m["heads"] * m["hd"]
    kv = m["kv_heads"] * m["hd"]
    return [(qk, m["d"]), (kv, m["d"]), (kv, m["d"]), (m["d"], qk)]

def decode_active_bytes(m):
    """Weight bytes touched per token (Q4): experts + shared-ish + attn."""
    e = sum(a * b for a, b in expert_gemv_shapes(m)) * m["used"]
    a = sum(x * y for x, y in attn_proj_shapes(m))
    return (e + a) * m["layers"] * BPW_Q4
