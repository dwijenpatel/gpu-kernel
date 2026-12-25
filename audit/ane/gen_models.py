# /// script
# requires-python = "==3.12.*"
# dependencies = ["coremltools==9.0", "numpy", "scikit-learn"]
# ///
"""Generate synthetic Core ML models (random weights) for the ANE probe.

usage: uv run gen_models.py OUTDIR name [name ...]
names:
  conv3_C_HW_D        D x [3x3 conv C->C on HWxHW, leaky-relu]
  pw_C_S_D[_q]        D x [1x1 conv C->C, S spatial positions]; S=1 is a matvec chain
  sh_C_S_D            like pw but all D layers share ONE weight (tests on-chip weight reuse)
  lin_C_S_D           same arithmetic with the `linear` op, input (S, C)
  mm_N_D              D x [dynamic matmul NxN by a second NxN input]
q: fp16 (default) | int8 (linear symmetric) | pal4 | pal8 (uniform LUT)
Every layer has its own weights (no dedupe); a leaky-relu blocks linear folding.
"""
import sys, os, time, json, zlib
import numpy as np, coremltools as ct
from coremltools.converters.mil import Builder as mb
import coremltools.optimize.coreml as cto

F16 = ct.converters.mil.mil.types.fp16
GAIN = 1 / np.sqrt(0.905)  # keeps variance flat through leaky_relu(0.9)

def w(rng, shape, fan):
    return (rng.standard_normal(shape, dtype=np.float32) * GAIN / np.sqrt(fan)).astype(np.float16)

def build(name):
    p = name.split("_"); k = p[0]; rng = np.random.default_rng(zlib.crc32(name.encode()))
    q = p[4] if len(p) > 4 else "fp16"
    if k == "mm":
        n, d = int(p[1]), int(p[2]); shp = (1, 1, n, n)
        specs = [mb.TensorSpec(shp, F16), mb.TensorSpec(shp, F16)]
    else:
        c, s, d = map(int, p[1:4])
        shp = {"conv3": (1, c, s, s), "pw": (1, c, 1, s), "sh": (1, c, 1, s), "lin": (s, c)}[k]
        specs = [mb.TensorSpec(shp, F16)]

    shared = w(rng, (c, c, 1, 1), c) if k == "sh" else None

    def body(x, y=None):
        if k == "sh": shared_c = mb.const(val=shared)
        for i in range(d):
            if k == "mm":
                x = mb.matmul(x=x, y=y)
            elif k == "lin":
                x = mb.linear(x=x, weight=w(rng, (c, c), c), bias=np.zeros(c, np.float16))
            elif k == "sh":
                x = mb.conv(x=x, weight=shared_c, pad_type="same")
            else:
                ks = 3 if k == "conv3" else 1
                x = mb.conv(x=x, weight=w(rng, (c, c, ks, ks), c * ks * ks), pad_type="same")
            x = mb.leaky_relu(x=x, alpha=np.float16(0.9), name="out" if i == d - 1 else f"r{i}")
        return x
    if k == "mm":
        prog = mb.program(input_specs=specs, opset_version=ct.target.iOS18)(lambda x, y: body(x, y))
    else:
        prog = mb.program(input_specs=specs, opset_version=ct.target.iOS18)(lambda x: body(x))
    m = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18,
                   compute_precision=None, skip_model_load=True)
    if q == "int8":
        m = cto.linear_quantize_weights(m, cto.OptimizationConfig(cto.OpLinearQuantizerConfig(
            mode="linear_symmetric", weight_threshold=0)))
    elif q.startswith("pal"):
        m = cto.palettize_weights(m, cto.OptimizationConfig(cto.OpPalettizerConfig(
            mode="uniform", nbits=int(q[3:]), weight_threshold=0)))
    return m

out = sys.argv[1]; os.makedirs(out, exist_ok=True)
for name in sys.argv[2:]:
    path = f"{out}/{name}.mlpackage"
    if os.path.exists(path): continue
    t = time.time()
    try:
        m = build(name); m.save(path)
        ops = {}
        for o in m._mil_program.functions["main"].operations if m._mil_program else []:
            ops[o.op_type] = ops.get(o.op_type, 0) + 1
        sz = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs)
        print(json.dumps(dict(model=name, mb=round(sz / 1e6, 2), build_s=round(time.time() - t, 1), ops=ops)), flush=True)
    except Exception as e:
        print(json.dumps(dict(model=name, error=str(e)[:300])), flush=True)
