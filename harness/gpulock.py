"""Machine-wide GPU exclusivity lock.

Why (2026-07-24 kernel panic, IOGPUMemory.cpp:550 prepare-count
underflow): two uncoordinated GPU-heavy python processes (campaign
evaluator strips + an 18.6GB wired mlx-lm bench) plus download page-
cache churn on a 24GB machine drove Metal buffer eviction/re-wire
races inside Apple's IOGPU driver and panicked the kernel. The driver
bug is Apple's; the coordination failure was ours.

Rule: EVERY GPU-heavy entrypoint in this repo (campaign evaluators,
E2E benches, audit/census orchestrators) takes THIS lock — one flock
file for the whole machine, not per-campaign.

Usage:
    from harness.gpulock import gpu_lock, gpu_busy
    with gpu_lock():          # blocks until exclusive
        ...
    gpu_busy() -> str|None    # who holds it (best effort), no blocking
"""

import contextlib
import fcntl
import os

LOCK_PATH = os.path.expanduser("~/.gpu-kernel.gpulock")


@contextlib.contextmanager
def gpu_lock(tag: str = ""):
    with open(LOCK_PATH, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.seek(0); f.truncate()
            f.write(f"{os.getpid()} {tag}\n")
            f.flush()
            yield
        finally:
            try:
                f.seek(0); f.truncate()
            except Exception:  # noqa: BLE001
                pass
            fcntl.flock(f, fcntl.LOCK_UN)


def gpu_busy():
    """Non-blocking probe: None if free, else holder info string."""
    try:
        with open(LOCK_PATH, "a+") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(f, fcntl.LOCK_UN)
                return None
            except BlockingIOError:
                f.seek(0)
                return f.read().strip() or "unknown holder"
    except Exception:  # noqa: BLE001
        return None
