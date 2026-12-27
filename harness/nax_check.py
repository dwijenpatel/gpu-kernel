"""Refuse to measure with an MLX that is off the Neural Accelerators.

Why (2026-12-27): MLX picks its matmul and attention kernels with
`metal::is_nax_available()`, which is false when the build lacked Metal 4
or a new enough SDK (`MLX_METAL_NO_NAX`), when the wheel was built for an
older macOS, or when macOS is older than 26.2. MLX then uses the shader
ALUs instead. Results are correct, nothing is logged, and fp16 matmul on a
base M5 drops from 13.7 to 3.8 TFLOPS (mlx 0.33.0, the macOS 26 wheel
against the macOS 15 one). Every `%roofline` figure taken that way is
wrong, and so is any A/B between two builds that differ in it.

MLX does not expose the flag to Python, so this tests the behaviour. It
times one fp16 matmul against packed fp16 FMAs, which can only run on the
shader ALUs. Without the accelerators, matmul cannot beat that rate. Both
sides run on the same machine in the same second, so the check needs no
stored ceiling and works on a device that has no profile yet.

    from harness.nax_check import require_nax
    require_nax()        # SystemExit if this MLX is off the accelerators

`harness.gpulock.gpu_lock` calls it on entry. Entry points that time MLX
without the lock call it themselves.

    uv run python -m harness.nax_check
"""

import time

import mlx.core as mx

# A base M5 measures 2.4 with the accelerators and 0.7 without.
MIN_RATIO = 1.5
_N = 2048
_THREADS, _ITERS, _CHAINS = 1 << 20, 512, 8
_OK = None

_FMA = """
    uint i = thread_position_in_grid.x;
    half2 b = half2(inp[(i + 1) % 1024], inp[(i + 3) % 1024]);
    half2 c = half2(inp[(i + 2) % 1024], inp[(i + 4) % 1024]);
    half2 a[8];
    for (int j = 0; j < 8; j++) a[j] = half2(inp[i % 1024]) + half2(j);
    for (uint k = 0; k < 512; k++) {
        a[0] = fma(a[0], b, c); a[1] = fma(a[1], b, c);
        a[2] = fma(a[2], b, c); a[3] = fma(a[3], b, c);
        a[4] = fma(a[4], b, c); a[5] = fma(a[5], b, c);
        a[6] = fma(a[6], b, c); a[7] = fma(a[7], b, c);
    }
    half2 s = a[0] + a[1] + a[2] + a[3] + a[4] + a[5] + a[6] + a[7];
    out[i % 1024] = float(s.x + s.y);
"""


def has_nax_hardware(arch=None):
    """Mirrors the generation test in MLX's `is_nax_available()`."""
    arch = arch or mx.device_info()["architecture"]     # "applegpu_g17g"
    digits = "".join(c for c in arch.rsplit("_", 1)[-1] if c.isdigit())
    return bool(digits) and int(digits) >= (18 if arch.endswith("p") else 17)


def _best_s(fn, seconds):
    """Fastest call. Other GPU work can only slow a call, never speed it up."""
    mx.eval(fn())
    best, end = float("inf"), time.perf_counter() + seconds
    while time.perf_counter() < end:
        t0 = time.perf_counter()
        mx.eval(fn())
        best = min(best, time.perf_counter() - t0)
    return best


def measure(seconds=0.15):
    """(matmul TFLOPS, shader TFLOPS), both fp16."""
    a = (mx.random.normal((_N, _N)) * 0.1).astype(mx.float16)
    x = mx.random.uniform(0.9, 1.1, (1024,)).astype(mx.float16)
    mx.eval(a, x)
    fma = mx.fast.metal_kernel(name="nax_check_fma", input_names=["inp"],
                               output_names=["out"], source=_FMA)
    mm = 2.0 * _N ** 3 / _best_s(lambda: a @ a, seconds)
    alu = (_THREADS * _ITERS * _CHAINS * 2 * 2) / _best_s(
        lambda: fma(inputs=[x], grid=(_THREADS, 1, 1), threadgroup=(256, 1, 1),
                    output_shapes=[(1024,)], output_dtypes=[mx.float32])[0],
        seconds)
    return mm / 1e12, alu / 1e12


def require_nax():
    """Exit unless this MLX uses the accelerators the GPU has. Runs once
    per process. Does nothing on GPUs without accelerators."""
    global _OK
    if _OK or not has_nax_hardware():
        return
    for seconds in (0.15, 0.6):         # a second, longer look before failing
        mm, alu = measure(seconds)
        if mm >= MIN_RATIO * alu:
            _OK = True
            return
    raise SystemExit(
        f"MLX is not using this GPU's Neural Accelerators: fp16 matmul ran "
        f"at {mm:.1f} TFLOPS against {alu:.1f} on the shader ALUs "
        f"(expected about 2.4x, required {MIN_RATIO}x).\n"
        f"Every timing from this MLX would be wrong. It is {mx.__version__}, "
        f"loaded from {mx.__file__}.\n"
        "Likely causes: a source build without Metal 4 or the macOS 26.2 "
        "SDK, a wheel built for an older macOS, or macOS older than 26.2. "
        "If other GPU work is running, stop it and retry.")


if __name__ == "__main__":
    print(f"mlx {mx.__version__}  {mx.device_info()['architecture']}")
    if has_nax_hardware():
        t0 = time.perf_counter()
        mm, alu = measure()
        print(f"fp16 matmul {mm:.1f} TFLOPS, shader ALUs {alu:.1f}, "
              f"ratio {mm / alu:.2f} ({time.perf_counter() - t0:.2f}s)")
        require_nax()
        print("ok: MLX is using the Neural Accelerators")
    else:
        print("this GPU has no Neural Accelerators; nothing to check")
