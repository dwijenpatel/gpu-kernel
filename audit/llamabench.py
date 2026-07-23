"""Phase 2 audit: llama.cpp E2E via llama-bench, scored as MBU.

Runs llama-bench per model config (loads the model itself — no server
must be running), parses JSON, converts decode tok/s to MBU using the
per-token active-weight bytes from audit.shapes.
"""

import json
import os
import subprocess

from audit.shapes import MODELS, PEAK_BW, decode_active_bytes

CONFIGS = [
    # (tag, model_key, path, extra llama-bench args, needs_wired_mb)
    ("day-20b", "gptoss20b",
     "~/models/gpt-oss-20b/gpt-oss-20b-MXFP4.gguf", [], 0),
    ("fast-35b", "qwen35b",
     "~/models/qwen3.6-35b/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf", [], 19000),
    ("lean-35b", "qwen35b",
     "~/models/qwen3.6-35b/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf",
     ["-ot", "blk\\.([0-9]|1[0-9]|2[0-9]|3[01])\\.ffn_.*_exps=CPU",
      "-mmp", "0"], 0),
]


def wired_limit_mb() -> int:
    out = subprocess.run(["sysctl", "-n", "iogpu.wired_limit_mb"],
                         capture_output=True, text=True).stdout.strip()
    return int(out or 0)


def run_one(tag, key, path, extra, pp, tg, reps):
    cmd = ["llama-bench", "-m", os.path.expanduser(path),
           "-p", str(pp), "-n", str(tg), "-r", str(reps),
           "-ngl", "999", "-o", "json"] + extra
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    if p.returncode != 0:
        return [dict(tag=tag, probe="ERROR", value=0.0, unit=p.stderr[-120:],
                     pct=0.0)]
    rows = []
    for rec in json.loads(p.stdout):
        tps = rec.get("avg_ts", 0.0)
        kind = "pp" if rec.get("n_prompt", 0) > 0 else "tg"
        if kind == "tg":
            mbu = tps * decode_active_bytes(MODELS[key]) / 1e9 / PEAK_BW * 100
            rows.append(dict(tag=tag, probe=f"tg{rec['n_gen']}", value=tps,
                             unit="tok/s", pct=mbu))
        else:
            rows.append(dict(tag=tag, probe=f"pp{rec['n_prompt']}", value=tps,
                             unit="tok/s", pct=0.0))
    return rows


def run(smoke=False):
    pp, tg, reps = (32, 16, 1) if smoke else (2048, 128, 3)
    out = []
    limit = wired_limit_mb()
    for tag, key, path, extra, need in CONFIGS:
        if smoke and tag != "day-20b":
            continue
        if need and (limit or 16384) < need:  # limit=0 means macOS default (~2/3 RAM)
            out.append(dict(tag=tag, probe="SKIPPED", value=0.0,
                            unit=f"wired_limit {limit}<{need}", pct=0.0))
            continue
        out.extend(run_one(tag, key, path, extra, pp, tg, reps))
    return out


def main(smoke=False):
    for r in run(smoke):
        print(f"{r['tag']:<10} {r['probe']:<10} {r['value']:>8.2f} "
              f"{r['unit']:<8} MBU={r['pct']:.1f}%")


if __name__ == "__main__":
    import sys
    main(smoke="--smoke" in sys.argv)
