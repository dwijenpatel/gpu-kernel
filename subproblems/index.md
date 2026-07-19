# Subproblems of GPU Kernel Programming

The six recurring problems every fast kernel solves. They interact —
tiling consumes the registers occupancy wants; fusion fights the need
for global synchronization — and kernel engineering is largely the art
of balancing them. Roughly ordered by when you confront each.

* [Decomposition and tiling](decomposition-and-tiling.md) - Carving a computation into tiles that map onto the thread hierarchy to maximize data reuse.
* [Memory access optimization](memory-access.md) - Coalescing, bank conflicts, vectorized and asynchronous loads — making the memory system run at full speed.
* [Occupancy and latency hiding](occupancy-and-latency-hiding.md) - Keeping arithmetic units busy while memory requests are in flight; the register/occupancy balancing act.
* [Specialized units and reduced precision](specialized-units.md) - Tensor cores, matrix intrinsics, and low-precision formats — where modern FLOPS actually live.
* [Synchronization and reductions](synchronization-and-reductions.md) - Coordinating threads that must share results — barriers, shuffles, atomics — and the parallel-reduction pattern.
* [Fusion and launch economics](fusion-and-launch-overhead.md) - Eliminating memory round-trips and launch overhead; FlashAttention as the flagship example.
