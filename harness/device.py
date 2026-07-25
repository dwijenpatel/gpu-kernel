"""Device probe + per-device profile cache.

Why (2026-07-24): every `%roofline` number in this repo was measured
against constants hardcoded for ONE machine — `PEAK_BW = 120.4`,
`PEAK_T16 = 15.4`, `TOTAL_RAM_GIB = 24.0`. That is fine for drawing
conclusions here and useless for comparing across machines, which is
exactly what the project needs to claim its kernels and its pothole map
are not M5-base artifacts.

Split of concerns, by what actually varies:

  PROBED LIVE (changes between runs on the same box)
    ram_gib, wired_limit_gib, os_wired_gib

  PER-DEVICE, STABLE (probed once, cached under telemetry/devices/)
    gpu_cores, architecture, device_name

  MEASURED, EXPENSIVE (census/audit writes these into the profile)
    peak_bw_gbs, peak_tflops_fp16, peak_tflops_int8

Anything derived from the GPU ARCHITECTURE rather than the chip TIER
does not belong here — simdgroup width (32), threadgroup memory (32 KB)
and the per-thread register budget are identical on M5 base/Pro/Max
because they are the same core replicated N times. Kernels may hardcode
those. What they must NOT hardcode is anything scaling with core count
or total bandwidth.

Usage:
    from harness.device import profile, gpu_cores, os_wired_gib
    p = profile()             # dict; raises if this device has no profile
    p["peak_bw_gbs"]

    uv run python -m harness.device          # print this device's profile
"""

import json
import os
import subprocess

_DIR = os.path.dirname(os.path.abspath(__file__))
PROFILE_DIR = os.path.join(os.path.dirname(_DIR), "telemetry", "devices")

_CACHE = {}


def _sysctl(name, cast=int):
    out = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True)
    return cast(out.stdout.strip())


def ram_gib():
    return _sysctl("hw.memsize") / 1024 ** 3


def gpu_cores():
    """GPU core count. Not exposed by MLX; comes from SPDisplaysDataType.
    This is THE number that must scale kernel grid sizing across tiers."""
    if "cores" in _CACHE:
        return _CACHE["cores"]
    out = subprocess.run(["system_profiler", "SPDisplaysDataType"],
                         capture_output=True, text=True).stdout
    cores = None
    for line in out.splitlines():
        if "Total Number of Cores" in line:
            cores = int(line.split(":")[1].strip().split()[0])
            break
    _CACHE["cores"] = cores
    return cores


def os_wired_gib():
    """Non-pageable OS memory, live. This is the real floor a workload
    must leave behind — NOT sum-of-RSS, which counts app pages the
    compressor is already holding at ~19:1."""
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = 16384
    for line in out.splitlines():
        if "page size of" in line:
            page = int(line.split("page size of")[1].split()[0])
        if "Pages wired down" in line:
            return int(line.split(":")[1].strip().rstrip(".")) * page / 1024 ** 3
    return 0.0


def _mlx_info():
    if "mlx" in _CACHE:
        return _CACHE["mlx"]
    import mlx.core as mx
    info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
    _CACHE["mlx"] = info
    return info


def wired_limit_gib():
    """GPU allocation cap. mlx-lm calls set_wired_limit() with exactly
    this value (generate.py:262), so cap + os_wired must fit in RAM."""
    return _mlx_info()["max_recommended_working_set_size"] / 1024 ** 3


def key():
    """Stable identity for the profile cache."""
    info = _mlx_info()
    return f"{info['architecture']}-{gpu_cores()}core"


def profile(require_measured=True):
    """Merge the cached per-device profile with live probes."""
    path = os.path.join(PROFILE_DIR, key() + ".json")
    if not os.path.exists(path):
        if require_measured:
            raise SystemExit(
                f"No device profile for {key()} at {path}.\n"
                "Measured ceilings (peak bandwidth, NA TFLOPS) cannot be "
                "guessed — every %roofline number depends on them. Run the "
                "census on this machine, then write its results here:\n"
                "  uv run python -m census.run_night\n"
                "See telemetry/devices/README.md for the schema.")
        return {}
    with open(path) as f:
        p = json.load(f)
    p.update(gpu_cores=gpu_cores(), ram_gib=ram_gib(),
             wired_limit_gib=wired_limit_gib(), os_wired_gib=os_wired_gib(),
             device_name=_mlx_info()["device_name"], key=key())
    return p


if __name__ == "__main__":
    p = profile()
    print(f"{p['device_name']}  [{p['key']}]")
    for k, v in sorted(p.items()):
        if k in ("device_name", "key"):
            continue
        print(f"  {k:22s} {v}" if not isinstance(v, float) else f"  {k:22s} {v:.2f}")
