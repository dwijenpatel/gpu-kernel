"""Census: SSD read throughput, alone and under GPU load.

Tests the flash-moe finding (SSD DMA and GPU compute share the memory
controller and contend) on M5. F_NOCACHE bypasses the page cache so
reads hit the SSD honestly. Also measures the inverse: GPU kernel
slowdown while SSD reads are active.

Test file lives at TELEMETRY-adjacent scratch, built from a repeated
64MB urandom block (APFS does not transparently compress file data,
but random bytes make this moot).
"""

import fcntl
import os
import random
import threading
import time

import mlx.core as mx

from harness.timing import time_kernel, time_once
from census.bandwidth import _copy_k, THREADS, TG

F_NOCACHE = 48
TEST_FILE = os.path.expanduser("~/models/census_ssd_test.bin")
CHUNK = 8 * 1024 * 1024


def ensure_file(size_gb: float) -> None:
    size = int(size_gb * 2**30)
    if os.path.exists(TEST_FILE) and os.path.getsize(TEST_FILE) >= size:
        return
    block = os.urandom(64 * 1024 * 1024)
    # F_NOCACHE on the WRITE fd too — otherwise the fresh file sits in
    # the page cache and "SSD" reads never touch the SSD (smoke test
    # caught this: 20GB/s reads, random > sequential).
    fd = os.open(TEST_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    fcntl.fcntl(fd, F_NOCACHE, 1)
    written = 0
    while written < size:
        written += os.write(fd, block)
    os.fsync(fd)
    os.close(fd)


def _open_nocache():
    fd = os.open(TEST_FILE, os.O_RDONLY)
    fcntl.fcntl(fd, F_NOCACHE, 1)
    return fd


def read_seq(limit_bytes: int) -> float:
    fd = _open_nocache()
    t0 = time.perf_counter()
    done = 0
    while done < limit_bytes:
        buf = os.read(fd, CHUNK)
        if not buf:
            os.lseek(fd, 0, 0)
            continue
        done += len(buf)
    dt = time.perf_counter() - t0
    os.close(fd)
    return done / dt / 1e9


def read_rand(n_reads: int, read_mb: int = 2) -> float:
    fd = _open_nocache()
    fsize = os.path.getsize(TEST_FILE)
    span = read_mb * 1024 * 1024
    align = 16384
    t0 = time.perf_counter()
    done = 0
    for _ in range(n_reads):
        off = random.randrange(0, max(1, fsize - span)) // align * align
        os.lseek(fd, off, 0)
        done += len(os.read(fd, span))
    dt = time.perf_counter() - t0
    os.close(fd)
    return done / dt / 1e9


class GpuLoad:
    """Runs the copy kernel in a loop on a background thread."""

    def __init__(self, size_mb: int = 256):
        n = size_mb * 1024 * 1024 // 4
        self.x = mx.random.normal((n,)).astype(mx.float32)
        self.nbuf = mx.array([n], dtype=mx.uint32)
        mx.eval(self.x)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def _fn(self):
        (o,) = _copy_k(inputs=[self.x, self.nbuf], grid=(THREADS, 1, 1),
                       threadgroup=(TG, 1, 1),
                       output_shapes=[self.x.shape], output_dtypes=[mx.float32])
        return o

    def _loop(self):
        while not self.stop.is_set():
            mx.eval(self._fn())

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join(timeout=10)

    def kernel_ms(self, iters=15):
        return time_kernel(self._fn, iters=iters, warmup=5,
                           warmup_seconds=0.5)["median_s"] * 1e3


def run(size_gb: float, seq_bytes: int, n_rand: int) -> list[dict]:
    ensure_file(size_gb)
    res = []
    res.append({"probe": "ssd_seq_alone", "gbs": read_seq(seq_bytes)})
    res.append({"probe": "ssd_rand_alone", "gbs": read_rand(n_rand)})
    load = GpuLoad()
    gpu_alone_ms = load.kernel_ms()
    with load:
        time.sleep(0.5)
        res.append({"probe": "ssd_seq_gpuload", "gbs": read_seq(seq_bytes)})
        res.append({"probe": "ssd_rand_gpuload", "gbs": read_rand(n_rand)})
    # inverse direction: GPU kernel timing while SSD streams
    stop = threading.Event()
    def ssd_loop():
        while not stop.is_set():
            read_seq(min(seq_bytes, 512 * 2**20))
    t = threading.Thread(target=ssd_loop, daemon=True)
    t.start()
    time.sleep(0.5)
    gpu_contended_ms = load.kernel_ms()
    stop.set()
    t.join(timeout=30)
    res.append({"probe": "gpu_copy_alone_ms", "gbs": gpu_alone_ms})
    res.append({"probe": "gpu_copy_ssdload_ms", "gbs": gpu_contended_ms})
    return res


def main(smoke: bool = False) -> None:
    size_gb = 0.5 if smoke else 4.0
    seq_bytes = int((0.4 if smoke else 3.0) * 2**30)
    n_rand = 64 if smoke else 512
    for r in run(size_gb, seq_bytes, n_rand):
        unit = "ms" if r["probe"].endswith("_ms") else "GB/s"
        print(f"{r['probe']:<22} {r['gbs']:>8.2f} {unit}")


if __name__ == "__main__":
    import sys
    main(smoke="--smoke" in sys.argv)
