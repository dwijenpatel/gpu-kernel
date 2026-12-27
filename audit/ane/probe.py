"""ANE probe orchestrator. usage: python3 probe.py SECTION ...   (stdlib only; needs uv and anerun, see its build line; ANE_WORK = dir holding anerun and models)

Each cell = one `anerun` process (fresh load, warm-up, timed window). A cell counts as ANE only if
MLComputePlan prefers ANE for >=90% of ops AND the ANE energy rail exceeds 0.05 W per busy second AND the output matches cpuOnly.
"""
import csv, json, os, subprocess, sys, tempfile, time, array, math
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = os.environ.get("ANE_WORK", os.path.join(tempfile.gettempdir(), "ane_probe"))
CSV = f"{REPO}/telemetry/ane_probe.csv"
RAIL = ["ANE", "GPU Energy", "CPU Energy", "DRAM", "DCS", "AMCC", "DISP"]
COLS = ["ts", "section", "tag", "model", "units", "valid_ane", "plan_ane_frac", "ane_supported_ops", "corr_cpu", "wmb", "mweights", "gflop",
        "n", "wall_s", "busy", "p05_ms", "p25_ms", "p50_ms", "p75_ms", "p95_ms", "load_s"] + \
       ["W_" + r.split()[0] for r in RAIL] + ["load1", "mem_json", "error"]

def gen(names):
    names = [n for n in names if not os.path.exists(f"{W}/m/{n}.mlpackage")]
    if names:
        p = subprocess.run(["uv", "run", "-q", f"{REPO}/audit/ane/gen_models.py", f"{W}/m", *names],
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=500)
        for l in p.stdout.splitlines():
            if '"error"' in l: print("GEN", l)

def geom(name):
    """(GFLOP, Mweights) per prediction; FLOPs count multiply and add."""
    p = name.split("_"); k = p[0]
    if k == "mm": n, d = int(p[1]), int(p[2]); return 2 * n**3 * d / 1e9, 0
    c, s, d = map(int, p[1:4]); ks = 9 if k == "conv3" else 1; pos = s * s if k == "conv3" else s
    return 2 * c * c * ks * pos * d / 1e9, c * c * ks * d / 1e6

def wmb(name):
    p = f"{W}/m/{name}.mlpackage"
    if not os.path.exists(p): return 0
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs if f == "weight.bin") / 1e6

def run(args, timeout=150):
    try:
        p = subprocess.run([f"{W}/anerun", *map(str, args)], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
        return json.loads(p.stdout.strip().splitlines()[-1])
    except Exception as e:
        return dict(error=repr(e)[:200])

def corr(a, b):
    x, y = array.array("f"), array.array("f")
    x.frombytes(open(a, "rb").read()); y.frombytes(open(b, "rb").read())
    st = max(1, len(x) // 20000); x, y = x[::st], y[::st]
    sx, sy, xy = (sum(i * i for i in x), sum(i * i for i in y), sum(i * j for i, j in zip(x, y)))
    return xy / math.sqrt(sx * sy) if sx * sy > 0 else 0.0

def write(section, tag, r):
    new = not os.path.exists(CSV)
    with open(CSV, "a", newline="") as f:
        w = csv.DictWriter(f, COLS, extrasaction="ignore")
        if new: w.writeheader()
        row = {k: r.get(k, "") for k in COLS}
        row.update(ts=time.strftime("%Y-%m-%dT%H:%M:%S"), section=section, tag=tag, wall_s=r.get("wall", ""),
                   load1=round(os.getloadavg()[0], 2), mem_json=json.dumps(r.get("mem_MB_footprint_rss_syswired_sysavail", "")))
        for k in RAIL: row["W_" + k.split()[0]] = round(r.get("W", {}).get(k, 0), 4)
        w.writerow(row)

def quiet_gate(limit_w=1.5, max_wait=float(os.environ.get("QUIET_WAIT", "0"))):
    """Wait for foreign CPU load to drop: idle CPU rail below limit_w for 1 s. Returns the last reading."""
    t = time.time()
    while True:
        c = run(["idle", 1])["W"]["CPU Energy"]
        if c < limit_w or time.time() - t > max_wait: return c

def cell(section, name, units="ane", secs=2, tag="", check=True, extra=(), quiet=False):
    if float(os.environ.get("QUIET_WAIT", "0")) > 0 and section != "duty": tag += f"|preCPU={quiet_gate():.1f}W"
    r = run([f"{W}/m/{name}.mlpackage", units, secs, "--dump", f"{W}/{name}.{units}.f32", *extra])
    r.setdefault("model", name); r.setdefault("units", units)
    r["gflop"], r["mweights"] = geom(name); r["wmb"] = round(wmb(name), 3)
    pl = r.get("plan", {}); t = sum(pl.values()) or 1
    r["plan_ane_frac"] = round(sum(v for k, v in pl.items() if k.startswith("ANE")) / t, 3)
    if units == "ane" and "error" not in r:
        ok = r["plan_ane_frac"] >= 0.9 and r["W"]["ANE"] / max(r["busy"], 1e-3) > 0.05 and r["out_bad"] == 0
        if check and ok:
            ref = f"{W}/{name}.cpu.f32"
            if not os.path.exists(ref): run([f"{W}/m/{name}.mlpackage", "cpu", 0.01, "--dump", ref, "--noplan"])
            r["corr_cpu"] = round(corr(f"{W}/{name}.ane.f32", ref), 5); ok = r["corr_cpu"] > 0.95
        r["valid_ane"] = int(ok)
    write(section, tag, r)
    if not quiet: show(r, tag)
    return r

def show(r, tag=""):
    if "error" in r: print(f"{r['model']:24s} {r['units']} ERROR {r['error'][:160]}", flush=True); return
    s = r["p50_ms"] / 1e3; w = r["W"]
    print(f"{r['model']:24s} {r['units']} {tag:8s} ok={r.get('valid_ane','-')} plan={r['plan_ane_frac']} sup={r.get('ane_supported_ops')} c={r.get('corr_cpu','')} "
          f"{r['wmb']:7.1f}MB p50={r['p50_ms']:.3f} [{r['p25_ms']:.3f},{r['p75_ms']:.3f}] p95={r['p95_ms']:.3f}ms "
          f"{r['gflop']/s/1e3:6.2f}TF {r['wmb']/1e3/s:6.1f}GB/s {r['mweights']/1e3/s:6.1f}Gw/s "
          f"ANE={w['ANE']:.2f} GPU={w['GPU Energy']:.2f} CPU={w['CPU Energy']:.2f} DRAM={w['DRAM']:.2f}W load={r['load_s']:.2f}s", flush=True)

def idle(section, secs=4, tag="idle"):
    r = run(["idle", secs]); write(section, tag, r); w = r["W"]
    print("idle " + " ".join(f"{k.split()[0]}={v:.3f}" for k, v in w.items()), flush=True); return r

def energy(models, rounds=3, secs=4):
    from harness.gpulock import gpu_lock
    gen(models)
    for i in range(rounds):
        for m in models:
            idle("energy", 3)
            for u in ("ane", "gpu", "cpu"):
                if u == "gpu":
                    with gpu_lock("ane_probe-energy", check_nax=False): cell("energy", m, u, secs, f"r{i}")
                else: cell("energy", m, u, secs, f"r{i}")
    idle("energy", 3)

def interfere(rounds=2, secs=6, kinds=("stream", "compute")):
    """Shared start time; each arm keeps running until the other's window has closed."""
    A = {"ane_stream": "pw_3072_1_20", "ane_compute": "conv3_256_64_16"}
    gen(A.values()); py = f"{REPO}/.venv/bin/python"
    def go(a, g, i):
        pre = quiet_gate(); at = time.time() + 4.5; pr = {}
        if g: pr["g"] = subprocess.Popen([py, f"{REPO}/audit/ane/gpu_load.py", g, str(secs), str(at), "1"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True)
        args = [f"{W}/m/{A[a]}.mlpackage", "ane", secs, "--tail", 1] if a else ["idle", secs]
        pr["a"] = subprocess.Popen([f"{W}/anerun", *map(str, args), "--at", str(at)], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True)
        out = {k: json.loads(p.communicate(timeout=60)[0].strip().splitlines()[-1]) for k, p in pr.items()}
        r = out["a"]; G = out.get("g"); tag = f"{a or 'none'}+{g or 'none'}:r{i}|preCPU={pre:.1f}W"
        if a:
            r["gflop"], r["mweights"] = geom(A[a]); r["wmb"] = round(wmb(A[a]), 3)
            pl = r["plan"]; r["plan_ane_frac"] = sum(v for k, v in pl.items() if k.startswith("ANE")) / sum(pl.values()); r["valid_ane"] = int(r["W"]["ANE"] > .05)
        if G: tag += f"|gpu={G['rate']:.2f}{G['unit']}[{G['rate_q'][0]:.2f},{G['rate_q'][1]:.2f}]"
        write("interfere", tag, r)
        ar = f"{r['wmb'] / r['p50_ms']:.1f}GB/s {r['gflop'] / r['p50_ms']:.2f}TF" if a else "-"
        print(f"{tag:75s} ANE {ar}  " + " ".join(f"{k.split()[0]}={v:.2f}" for k, v in r["W"].items()) + (f" gpuwarm={G['warm_s']:.1f}" if G else ""), flush=True)
    for i in range(rounds):
        for g in kinds:
            go(None, g, i)
            for a in A: go(a, None, i); go(a, g, i)
            go(None, g, i)

def wake(name, units, gaps, budget):
    gen([name]); r = run([f"{W}/m/{name}.mlpackage", units, 0.5, "--gaps", gaps, "--gapbudget", budget], timeout=400)
    r.setdefault("units", units); r["model"] = name; r["wmb"] = round(wmb(name), 3)
    med = lambda v: sorted(v)[len(v) // 2]
    if "error" in r: print(r); write("wake", "err", r); return
    for g, v in r["wake_first_ms"].items():
        w = r["wake_second_ms"][g]
        row = dict(r, n=len(v), p50_ms=med(v), p05_ms=min(v), p95_ms=max(v), valid_ane=int(units == "ane" and r["W"]["ANE"] > .05), error="")
        write("wake", f"gap={g}s;second_p50_ms={med(w):.4f};p05/p95=min/max", row)
        print(f"wake {name} {units} gap={g}s n={len(v)} first p50={med(v):.3f} min={min(v):.3f} max={max(v):.3f} | second p50={med(w):.3f} | steady {r['p50_ms']:.3f}ms ANE={r['W']['ANE']:.2f}W", flush=True)

def duty(items, secs=60, base=25):
    """Burst every 1 s; idle windows before, between and after."""
    prev = idle("duty", base)
    for name, burst in items:
        gen([name]); r = cell("duty", name, "ane", secs, f"burst{burst}/1s", check=False, extra=["--period", 1, "--burst", burst])
        nxt = idle("duty", base)
        d = {k: 1000 * (r["W"][k] - (prev["W"][k] + nxt["W"][k]) / 2) for k in RAIL}
        print(f"duty {name} burst={burst} busy={r['busy']:.4f} added mW: " + " ".join(f"{k.split()[0]}={v:.1f}" for k, v in d.items()), flush=True)
        prev = nxt

if __name__ == "__main__":
    sec, names = sys.argv[1], sys.argv[2:]
    sys.path.insert(0, REPO)
    if sec == "energy": energy(names, rounds=int(os.environ.get("ROUNDS", "3"))); sys.exit()
    if sec == "interfere": interfere(rounds=int(os.environ.get("ROUNDS", "2")), kinds=names or ("stream", "compute")); sys.exit()
    if sec == "wake": wake(names[0], names[1], names[2], names[3]); sys.exit()
    if sec == "duty": duty([(n.split(":")[0], int(n.split(":")[1])) for n in names]); sys.exit()
    units = os.environ.get("UNITS", "ane").split(","); secs = float(os.environ.get("SECS", "2"))
    gen(names)
    for n in names:
        for u in units: cell(sec, n, u, secs)
