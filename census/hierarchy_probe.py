"""Census: the memory hierarchy between registers and DRAM.

Fills the "no number" rows of docs/m5-architecture.html section 02b:

  P1  pointer-chase latency staircase  -> L1 / L2 / SLC sizes + latency per level
  P2  threadgroup-memory latency       -> chase in threadgroup vs device memory
  P3  threadgroup-memory bandwidth     -> aggregate strided reads, tg vs device
  P4  occupancy vs tg allocation       -> physical threadgroup pool per core
  P5  occupancy vs register pressure   -> register file per core (BOUND, not size:
                                          the compiler may spill before the file
                                          fills, so the knee is a lower bound)
  P6  shared-L2 contention             -> per-threadgroup bandwidth vs concurrency
  P7  page-local vs full-random gather -> separates TLB reach from cache capacity

Safety (METHODOLOGY 6): every kernel has a fixed trip count; the largest
buffer is 256 MB against 24 GB; the runner holds the machine-wide GPU
lock. Nothing here can grow, recurse, or wait.

Run:   uv run python -m census.hierarchy_probe            # one round
       uv run python -m census.hierarchy_probe --rounds 3 # census pattern
Smoke: uv run python -m census.hierarchy_probe --smoke
"""

import argparse
import csv
import datetime
import os
import statistics
import time

import mlx.core as mx
import numpy as np

from harness.gpulock import gpu_lock
from harness.timing import time_kernel

_HDR = "#include <metal_stdlib>\nusing namespace metal;\n"
_KC = {}  # compiled-kernel cache


def _kernel(name, src, inputs, outputs=("out",)):
    key = (name, src)
    if key not in _KC:
        _KC[key] = mx.fast.metal_kernel(
            name=name, input_names=list(inputs), output_names=list(outputs),
            header=_HDR, source=src)
    return _KC[key]


def _perm_indices(n_nodes, rng, node_stride=32):
    """Cyclic random permutation over n_nodes; entry j holds the *element*
    index of the next node. Nodes are node_stride uint32s apart (128 B)."""
    order = rng.permutation(n_nodes)
    nxt = np.empty(n_nodes, dtype=np.uint32)
    nxt[order[:-1]] = order[1:]
    nxt[order[-1]] = order[0]
    buf = np.zeros(n_nodes * node_stride, dtype=np.uint32)
    buf[::node_stride] = nxt * node_stride
    return mx.array(buf)


# ---------------------------------------------------------------- P1
_CHASE = """
    uint idx = 0;
    uint n = hops[0];
    for (uint h = 0; h < n; ++h) idx = buf[idx];
    out[0] = idx;
"""


def p1_latency_staircase(smoke=False):
    """Single-thread pointer chase; ns/hop vs working set (128 B nodes)."""
    k = _kernel("chase", _CHASE, ["buf", "hops"])
    sizes_kb = ([8, 256, 8192] if smoke else
                [2, 4, 8, 16, 32, 64, 128, 256, 512,
                 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072])
    rng = np.random.default_rng(7)
    rows = []
    for kb in sizes_kb:
        n_nodes = max(kb * 1024 // 128, 4)
        buf = _perm_indices(n_nodes, rng)
        hops = 1 << (16 if smoke else (20 if kb <= 8192 else 18))
        hops_a = mx.array([hops], dtype=mx.uint32)

        def fn(b, h):
            (o,) = k(inputs=[b, h], grid=(1, 1, 1), threadgroup=(1, 1, 1),
                     output_shapes=[(1,)], output_dtypes=[mx.uint32])
            return o
        t = time_kernel(fn, buf, hops_a, iters=5 if smoke else 15,
                        warmup=2, warmup_seconds=0 if smoke else 0.3)
        rows.append({"probe": "p1_chase", "param": kb,
                     "value": t["median_s"] / hops * 1e9,
                     "unit": "ns_per_hop", "iqr_rel": t["iqr_rel"]})
        del buf
    return rows


# ---------------------------------------------------------------- P2
def _tg_chase_src(n_nodes):
    return f"""
    threadgroup uint tg[{n_nodes}];
    uint lid = thread_position_in_threadgroup.x;
    for (uint j = lid; j < {n_nodes}; j += threads_per_threadgroup.x)
        tg[j] = buf[j * 32] / 32;   // element index -> node index
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {{
        uint idx = 0;
        uint n = hops[0];
        for (uint h = 0; h < n; ++h) idx = tg[idx];
        out[0] = idx;
    }}
"""


def p2_tg_latency(smoke=False):
    """Chase inside threadgroup memory vs the same footprint in device."""
    rng = np.random.default_rng(11)
    rows = []
    for kb in ([8] if smoke else [4, 8, 16, 24]):
        n_nodes = kb * 1024 // 128          # same node count as a P1 chase
        buf = _perm_indices(n_nodes, rng)
        hops = 1 << (14 if smoke else 20)
        hops_a = mx.array([hops], dtype=mx.uint32)
        ktg = _kernel(f"tgchase{kb}", _tg_chase_src(n_nodes), ["buf", "hops"])

        def fn(b, h):
            (o,) = ktg(inputs=[b, h], grid=(32, 1, 1), threadgroup=(32, 1, 1),
                       output_shapes=[(1,)], output_dtypes=[mx.uint32])
            return o
        t = time_kernel(fn, buf, hops_a, iters=5 if smoke else 15,
                        warmup=2, warmup_seconds=0 if smoke else 0.3)
        rows.append({"probe": "p2_tg_chase", "param": kb,
                     "value": t["median_s"] / hops * 1e9,
                     "unit": "ns_per_hop", "iqr_rel": t["iqr_rel"]})
    return rows


# ---------------------------------------------------------------- P3
_TG_BW = """
    threadgroup float tg[4096];
    uint lid = thread_position_in_threadgroup.x;
    for (uint j = lid; j < 4096; j += threads_per_threadgroup.x)
        tg[j] = buf[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc = 0.0f;
    uint n = reps[0];
    for (uint r = 0; r < n; ++r)
        for (uint j = lid; j < 4096; j += 256)
            acc += tg[j];
    out[thread_position_in_grid.x % 1024] = acc;
"""
_DEV_BW = """
    uint lid = thread_position_in_threadgroup.x;
    uint base = (thread_position_in_grid.x / 256) * 4096;
    float acc = 0.0f;
    uint n = reps[0];
    for (uint r = 0; r < n; ++r)
        for (uint j = lid; j < 4096; j += 256)
            acc += buf[base + j];
    out[thread_position_in_grid.x % 1024] = acc;
"""


def p3_tg_bandwidth(smoke=False):
    """Aggregate strided-read bandwidth: 16 KB in threadgroup memory vs the
    same 16 KB per threadgroup resident in cache. 40 threadgroups x 256."""
    tgs, reps = 40, (64 if smoke else 4096)
    ktg = _kernel("tgbw", _TG_BW, ["buf", "reps"])
    kdv = _kernel("devbw", _DEV_BW, ["buf", "reps"])
    buf = mx.random.normal((tgs * 4096,)).astype(mx.float32)
    reps_a = mx.array([reps], dtype=mx.uint32)
    rows = []
    for name, k in (("p3_tg_bw", ktg), ("p3_dev_bw", kdv)):
        def fn(b, r, _k=k):
            (o,) = _k(inputs=[b, r], grid=(tgs * 256, 1, 1),
                      threadgroup=(256, 1, 1),
                      output_shapes=[(1024,)], output_dtypes=[mx.float32])
            return o
        t = time_kernel(fn, buf, reps_a, iters=5 if smoke else 15,
                        warmup=2, warmup_seconds=0 if smoke else 0.3)
        gbs = tgs * reps * 4096 * 4 / t["median_s"] / 1e9
        rows.append({"probe": name, "param": 16, "value": gbs,
                     "unit": "GB_s_aggregate", "iqr_rel": t["iqr_rel"]})
    return rows


# ---------------------------------------------------------------- P4
def _occ_src(tg_floats):
    return f"""
    threadgroup float pad[{tg_floats}];
    uint lid = thread_position_in_threadgroup.x;
    pad[lid % {tg_floats}] = buf[lid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc = pad[lid % {tg_floats}] + 1.0f;
    uint n = iters[0];
    for (uint j = 0; j < n; ++j) acc = fma(acc, 1.0000001f, 1e-7f);
    out[thread_position_in_grid.x % 1024] = acc;
"""


def p4_tg_pool(smoke=False):
    """Fixed dependent-FMA work per threadgroup (one simdgroup each);
    total time vs threadgroup-memory allocation reveals residency."""
    tgs, iters = 400, (2000 if smoke else 40000)
    buf = mx.random.normal((1024,)).astype(mx.float32)
    it = mx.array([iters], dtype=mx.uint32)
    rows = []
    for kb in ([4, 32] if smoke else [1, 2, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32]):
        k = _kernel(f"occ{kb}", _occ_src(kb * 256), ["buf", "iters"])

        def fn(b, i, _k=k):
            (o,) = _k(inputs=[b, i], grid=(tgs * 32, 1, 1),
                      threadgroup=(32, 1, 1),
                      output_shapes=[(1024,)], output_dtypes=[mx.float32])
            return o
        t = time_kernel(fn, buf, it, iters=5 if smoke else 15,
                        warmup=2, warmup_seconds=0 if smoke else 0.3)
        rows.append({"probe": "p4_occupancy", "param": kb,
                     "value": t["median_s"] * 1e3, "unit": "ms_total",
                     "iqr_rel": t["iqr_rel"]})
    return rows


# ---------------------------------------------------------------- P5
def _reg_src(nreg):
    body = "\n".join(
        f"    acc{i} = fma(acc{i}, x, {i + 1}.0e-7f);" for i in range(nreg))
    decl = "\n".join(
        f"    float acc{i} = buf[{i} % 1024] + {i}.0f;" for i in range(nreg))
    tail = " + ".join(f"acc{i}" for i in range(nreg))
    return f"""
{decl}
    float x = 1.0000001f;
    uint n = iters[0];
    for (uint j = 0; j < n; ++j) {{
{body}
    }}
    out[thread_position_in_grid.x % 1024] = {tail};
"""


def p5_register_pressure(smoke=False):
    """Independent FMA streams: throughput per FMA rises with ILP, then
    falls when register demand cuts resident simdgroups / spills."""
    tgs, iters = 400, (200 if smoke else 4000)
    buf = mx.random.normal((1024,)).astype(mx.float32)
    it = mx.array([iters], dtype=mx.uint32)
    rows = []
    for nreg in ([8, 64] if smoke else [4, 8, 16, 24, 32, 48, 64, 96, 128, 160]):
        k = _kernel(f"reg{nreg}", _reg_src(nreg), ["buf", "iters"])

        def fn(b, i, _k=k):
            (o,) = _k(inputs=[b, i], grid=(tgs * 32, 1, 1),
                      threadgroup=(32, 1, 1),
                      output_shapes=[(1024,)], output_dtypes=[mx.float32])
            return o
        t = time_kernel(fn, buf, it, iters=5 if smoke else 15,
                        warmup=2, warmup_seconds=0 if smoke else 0.3)
        # ns per (iteration x register-chain step), lower = healthier
        ns = t["median_s"] / (iters * nreg) * 1e9
        rows.append({"probe": "p5_regs", "param": nreg, "value": ns,
                     "unit": "ns_per_fma_slot", "iqr_rel": t["iqr_rel"]})
    return rows


# ---------------------------------------------------------------- P6
_STREAM = """
    uint tg = thread_position_in_grid.x / 256;
    uint lid = thread_position_in_threadgroup.x;
    uint fpg = fp[0];                 // floats per threadgroup footprint
    uint base = tg * fpg;
    float acc = 0.0f;
    uint n = reps[0];
    for (uint r = 0; r < n; ++r)
        for (uint j = lid; j < fpg; j += 256)
            acc += buf[base + j];
    out[thread_position_in_grid.x % 1024] = acc;
"""


def p6_l2_contention(smoke=False):
    """Per-threadgroup streaming bandwidth over a private footprint, vs
    the number of concurrent threadgroups. Contention at a shared level
    shows as per-threadgroup bandwidth falling with concurrency."""
    k = _kernel("stream", _STREAM, ["buf", "fp", "reps"])
    rows = []
    for kb in ([128] if smoke else [64, 128, 512]):
        fpg = kb * 256
        for tgs in ([1, 10] if smoke else [1, 2, 5, 10, 20]):
            buf = mx.random.normal((tgs * fpg,)).astype(mx.float32)
            reps = 16 if smoke else max(8, (1 << 24) // fpg)
            fp_a = mx.array([fpg], dtype=mx.uint32)
            rp_a = mx.array([reps], dtype=mx.uint32)

            def fn(b, f, r):
                (o,) = k(inputs=[b, f, r], grid=(tgs * 256, 1, 1),
                         threadgroup=(256, 1, 1),
                         output_shapes=[(1024,)], output_dtypes=[mx.float32])
                return o
            t = time_kernel(fn, buf, fp_a, rp_a, iters=5 if smoke else 12,
                            warmup=2, warmup_seconds=0 if smoke else 0.3)
            per_tg = fpg * 4 * reps / t["median_s"] / 1e9
            rows.append({"probe": f"p6_l2_{kb}kb", "param": tgs,
                         "value": per_tg, "unit": "GB_s_per_tg",
                         "iqr_rel": t["iqr_rel"]})
            del buf
    return rows


# ---------------------------------------------------------------- P7
def p7_tlb_vs_cache(smoke=False):
    """Pointer chase at fixed working set, with node placement confined to
    blocks. Full-random stresses cache AND TLB; page-local (16 KB blocks)
    keeps TLB pressure near zero at the same cache footprint. The spread
    between the two curves is address translation, not capacity."""
    k = _kernel("chase", _CHASE, ["buf", "hops"])
    rng = np.random.default_rng(23)
    rows = []
    for mb in ([8, 64] if smoke else [4, 8, 16, 32, 64, 128]):
        n_nodes = mb * 1024 * 1024 // 128
        for mode, block_nodes in (("full", n_nodes), ("page", 16384 // 128)):
            # permutation that walks blocks in random order, random inside
            n_blocks = n_nodes // block_nodes
            border = rng.permutation(n_blocks)
            order = np.concatenate([
                b * block_nodes + rng.permutation(block_nodes)
                for b in border]).astype(np.uint32)
            nxt = np.empty(n_nodes, dtype=np.uint32)
            nxt[order[:-1]] = order[1:]
            nxt[order[-1]] = order[0]
            buf = np.zeros(n_nodes * 32, dtype=np.uint32)
            buf[::32] = nxt * 32
            buf = mx.array(buf)
            hops = 1 << (14 if smoke else 18)
            hops_a = mx.array([hops], dtype=mx.uint32)

            def fn(b, h):
                (o,) = k(inputs=[b, h], grid=(1, 1, 1), threadgroup=(1, 1, 1),
                         output_shapes=[(1,)], output_dtypes=[mx.uint32])
                return o
            t = time_kernel(fn, buf, hops_a, iters=4 if smoke else 10,
                            warmup=2, warmup_seconds=0 if smoke else 0.3)
            rows.append({"probe": f"p7_{mode}", "param": mb,
                         "value": t["median_s"] / hops * 1e9,
                         "unit": "ns_per_hop", "iqr_rel": t["iqr_rel"]})
            del buf
    return rows


# ---------------------------------------------------------------- runner
PROBES = [p1_latency_staircase, p2_tg_latency, p3_tg_bandwidth,
          p4_tg_pool, p5_register_pressure, p6_l2_contention,
          p7_tlb_vs_cache]

CSV_PATH = os.path.join(os.path.dirname(__file__), "..",
                        "telemetry", "hierarchy.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--gap-seconds", type=float, default=0.0)
    args = ap.parse_args()

    with gpu_lock("hierarchy_probe"):
        # burn-in: restore DVFS state before anything is recorded
        if not args.smoke:
            junk = mx.random.normal((2048, 2048))
            for _ in range(30):
                mx.eval(junk @ junk)
            mx.synchronize()

        new = not os.path.exists(CSV_PATH)
        with open(CSV_PATH, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["ts", "round", "probe", "param",
                            "value", "unit", "iqr_rel"])
            for rnd in range(1, args.rounds + 1):
                for probe in PROBES:
                    t0 = time.time()
                    for r in probe(smoke=args.smoke):
                        w.writerow([datetime.datetime.now().isoformat(
                            timespec="seconds"), rnd, r["probe"], r["param"],
                            f"{r['value']:.4f}", r["unit"],
                            f"{r['iqr_rel']:.4f}"])
                        print(f"r{rnd} {r['probe']:<14} {r['param']:>7} "
                              f"{r['value']:>10.2f} {r['unit']}")
                    f.flush()
                    print(f"   [{probe.__name__} {time.time()-t0:.0f}s]")
                if rnd < args.rounds and args.gap_seconds:
                    time.sleep(args.gap_seconds)


if __name__ == "__main__":
    main()
