# Platforms — The Practical Domains

GPU kernel programming splits into vendor domains that share concepts
but differ in languages, hardware features, libraries, tooling, and
maturity. The two that matter for this bundle's purpose are NVIDIA
(the incumbent standard) and Apple Silicon (the local-inference
challenger and the target of the next investigation phase).

* [NVIDIA / CUDA](nvidia-cuda.md) - The incumbent: the CUDA stack, hardware line, library and tooling ecosystem, and why it dominates.
* [Apple Silicon / Metal](apple-silicon.md) - The unified-memory challenger: M-series hardware, Metal/MSL, the MPS/MLX/llama.cpp software layers.
* [Apple GPU reverse engineering](apple-gpu-reverse-engineering.md) - Why the ISA is undocumented and the community efforts that documented it anyway — applegpu, Asahi Linux, metal-benchmarks, Rigel.
* [Other platforms](other-platforms.md) - AMD ROCm/HIP, Intel oneAPI/SYCL, and non-GPU accelerators, briefly.
* [Portability layers](portability-layers.md) - Triton, compiler stacks, and the standards graveyard — why write-once kernels remain elusive.
* [NVIDIA vs. Apple comparison](nvidia-vs-apple.md) - The direct side-by-side: hardware philosophy, programming model, ecosystem, and what transfers.
