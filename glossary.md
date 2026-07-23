---
type: Glossary
title: Glossary
description: One-line definitions of every domain term used in this bundle, alphabetical.
tags: [reference]
timestamp: 2026-07-19T00:00:00Z
---

# A–C

- **ANE (Apple Neural Engine)** — Fixed-function ML accelerator on M-series chips; reachable only via Core ML, not kernel-programmable.
- **Arithmetic intensity** — FLOPs performed per byte moved to/from device memory; decides compute- vs. memory-bound.
- **Atomics** — Indivisible read-modify-write memory operations (e.g. `atomicAdd`); safe under concurrency, serialize under contention.
- **Bank conflict** — Multiple threads of a warp hitting different addresses in the same shared-memory bank, serializing access.
- **Barrier** — Synchronization point all threads of a block must reach before any proceeds (`__syncthreads`).
- **Batching** — Serving multiple requests in one model pass so weights are read once per step, shared across requests.
- **BF16 / FP16 / FP8 / INT4** — Reduced-precision number formats (16/16/8/4 bits) trading accuracy for bandwidth and compute.
- **Block / threadblock (CUDA); threadgroup (Metal)** — Group of threads that share fast on-chip memory and can barrier-sync.
- **Coalescing** — Hardware merging of a warp's adjacent memory accesses into few wide transactions; requirement for full bandwidth.
- **Compute-bound** — Limited by arithmetic throughput rather than memory bandwidth.
- **Continuous batching** — Serving scheduler admitting/retiring requests every decode step to keep batches full.
- **Cooperative tensor** — Metal 4 register-resident tensor divided among a threadgroup's threads; lets a matmul's output receive in-register epilogues (softmax, activations) before any memory store.
- **CUDA** — NVIDIA's proprietary GPU computing platform and C++ dialect.
- **CUTLASS** — NVIDIA's open C++ template library for GEMM-class kernels.

# D–K

- **Decode** — The token-by-token generation phase of LLM inference; memory-bandwidth-bound.
- **DVFS** — Dynamic voltage/frequency scaling: the GPU re-clocks itself with load; idle gaps slow clocks, corrupting naive benchmarks (fix: time-based warmup).
- **Device / host** — The GPU / the CPU orchestrating it.
- **Divergence** — Threads within one warp taking different branches, forcing both paths to execute.
- **Dynamic caching** — M3+ GPU hardware allocating register/cache/threadgroup storage on demand.
- **FLOPS / TFLOPS** — Floating-point operations per second / trillions thereof.
- **FlashAttention** — Fused, tiled attention kernel that never materializes the N×N score matrix; enabled long context.
- **Fusion (kernel fusion)** — Combining multiple logical ops into one kernel so intermediates stay on-chip.
- **Gather floor** — Bandwidth under fully random access (~7 GB/s on base M5 vs ~120 streaming); the cost of scattered reads such as unbatched MoE expert fetches.
- **GEMM** — General matrix multiply; the dominant kernel family in ML.
- **GGUF** — llama.cpp's single-file weight format: quantized tensors + self-describing architecture metadata.
- **Grid** — All blocks of one kernel launch.
- **HBM** — High-bandwidth memory; stacked DRAM on datacenter GPUs (3+ TB/s).
- **HIP / ROCm** — AMD's CUDA-clone kernel language / GPU compute platform.
- **Kernel** — A function executed on the GPU by many threads at once, each selecting its data by thread ID.
- **KV cache** — Stored per-token attention keys/values, avoiding recomputation; major memory consumer during LLM serving.

# L–P

- **Latency / throughput** — Time for one operation / operations completed per second.
- **Launch overhead** — Fixed CPU+driver cost (~µs) of starting a kernel.
- **Memory-bound** — Limited by memory bandwidth rather than arithmetic.
- **MFU / MBU** — Model FLOPs/bandwidth utilization: achieved fraction of hardware peak compute/bandwidth.
- **MLX** — Apple's open-source, unified-memory-native ML array framework with its own Metal kernels.
- **MPS (Metal Performance Shaders)** — Apple's closed library of pre-built Metal kernels; backs PyTorch's `mps` device.
- **MSL (Metal Shading Language)** — Apple's C++14-based kernel language.
- **Occupancy** — Resident warps per SM as a fraction of hardware maximum; the latency-hiding budget.
- **Online softmax** — Block-at-a-time softmax reformulation maintaining running max/sum; enables attention fusion.
- **PagedAttention** — vLLM's paged KV-cache scheme plus the attention kernel that reads scattered pages at speed.
- **PCIe / NVLink** — Buses connecting CPU↔GPU / GPU↔GPU on discrete systems.
- **Prefill** — Parallel ingestion of the prompt; compute-bound; determines TTFT.
- **PTX / SASS** — NVIDIA's stable virtual assembly / actual machine code.

# Q–Z

- **Quantization** — Storing weights (or activations/KV) in fewer bits with scale factors; trades accuracy for bandwidth/capacity.
- **Reduction** — Combining many values into one (sum, max) via a logarithmic tree of parallel steps.
- **Registers** — Fastest per-thread storage; consumption gates occupancy.
- **Ridge point** — Peak compute ÷ peak bandwidth (FLOP/byte); below it a kernel is memory-bound, above it compute-bound. Measured 128 FLOP/byte on base M5 (fp16).
- **Roofline model** — Attainable performance = min(peak compute, bandwidth × arithmetic intensity).
- **Shared memory (CUDA) / threadgroup memory (Metal)** — Programmer-managed on-chip scratchpad shared within a block.
- **SIMT** — Single instruction, multiple threads: warps execute in lockstep on per-thread data.
- **simdgroup** — Metal's warp: 32 threads with shuffle/reduce/matrix intrinsics.
- **SM (streaming multiprocessor)** — NVIDIA's per-GPU processing unit hosting resident blocks; Apple equivalent: GPU core.
- **Speculative decoding** — Draft model proposes tokens; target model verifies them in one parallel (compute-shaped) pass.
- **Tensor core** — Dedicated matrix-multiply-accumulate hardware; the bulk of modern GPU FLOPS.
- **Tensor ops (Metal 4)** — MSL API (`mpp::tensor_ops::matmul2d` + `metal::tensor`) that programs the M5 Neural Accelerators from shaders; accepts fp16/bf16/int8 and packed 4-bit operands.
- **Tile** — Rectangular sub-region of data processed as a unit by one level of the thread hierarchy.
- **TMA (Tensor Memory Accelerator)** — Hopper engine that moves whole tensor tiles asynchronously from descriptors.
- **Triton** — Python-embedded block-level kernel language/compiler; the research lingua franca. No production Metal backend.
- **TTFT / TPOT** — Time to first token / time per output token: the two user-facing latency metrics.
- **Unified memory** — Single physical RAM pool shared by CPU and GPU (Apple Silicon); eliminates transfer copies.
- **Warp / wavefront** — NVIDIA's (32) / AMD's (64 or 32) lockstep execution unit.
- **Warp shuffle** — Direct register-to-register exchange between threads of a warp.
- **Warp specialization** — Assigning producer (memory) and consumer (compute) roles to different warps of a block.
