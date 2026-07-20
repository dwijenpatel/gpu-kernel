#!/usr/bin/env python3
"""Farm a coding task to the local LLM server and capture telemetry.

Usage:
  farm.py "write a python function that ..."             # prompt as arg
  farm.py --file task.md --tag refactor-utils            # prompt from file
  echo "prompt" | farm.py --tag quick                    # prompt from stdin

Result text -> stdout. Telemetry summary -> stderr, full record appended
as one JSON line to telemetry/farm.jsonl (override: LLM_FARM_TELEMETRY).
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
import urllib.error
import urllib.request

DEFAULT_TELEMETRY = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "telemetry", "farm.jsonl",
)


def hw_info():
    try:
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                              capture_output=True, text=True).stdout.strip()
        mem = int(subprocess.run(["sysctl", "-n", "hw.memsize"],
                                 capture_output=True, text=True).stdout.strip())
        return {"chip": chip, "mem_gb": round(mem / 2**30), "os": platform.mac_ver()[0]}
    except Exception:
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt", nargs="?", help="task prompt (or use --file / stdin)")
    ap.add_argument("--file", help="read prompt from file")
    ap.add_argument("--system", default="You are an expert software engineer. "
                    "Complete the task precisely. Output code in fenced blocks.")
    ap.add_argument("--tag", default="untagged", help="task label for telemetry")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8090)))
    ap.add_argument("--temp", type=float, default=0.2)
    args = ap.parse_args()

    if args.file:
        prompt = open(args.file).read()
    elif args.prompt:
        prompt = args.prompt
    else:
        prompt = sys.stdin.read()

    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
    payload = {
        "messages": [{"role": "system", "content": args.system},
                     {"role": "user", "content": prompt}],
        "max_tokens": args.max_tokens,
        "temperature": args.temp,
        "stream": False,
        "timings_per_token": False,
    }

    t0 = time.time()
    req = urllib.request.Request(url, json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            resp = json.load(r)
    except urllib.error.URLError as e:
        sys.exit(f"server not reachable on port {args.port} "
                 f"(start with tools/llm-farm/serve.sh): {e}")
    wall_s = time.time() - t0

    text = resp["choices"][0]["message"]["content"]
    usage = resp.get("usage", {})
    timings = resp.get("timings", {})  # llama-server extension

    record = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "tag": args.tag,
        "model": resp.get("model", "unknown"),
        "wall_s": round(wall_s, 2),
        "ttft_ms": timings.get("prompt_ms"),          # prefill time ≈ TTFT
        "prefill_tps": timings.get("prompt_per_second"),
        "gen_tps": timings.get("predicted_per_second"),
        "tokens": {
            "cached_in": timings.get("cache_n"),
            "in": usage.get("prompt_tokens"),
            "out": usage.get("completion_tokens"),
        },
        "timings_raw": timings,
        "hw": hw_info(),
    }

    path = os.environ.get("LLM_FARM_TELEMETRY", DEFAULT_TELEMETRY)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")

    print(text)
    print(f"[farm] tag={args.tag} wall={wall_s:.1f}s "
          f"ttft={record['ttft_ms']}ms gen={record['gen_tps']} tok/s "
          f"in={record['tokens']['in']} cached={record['tokens']['cached_in']} "
          f"out={record['tokens']['out']} -> {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
