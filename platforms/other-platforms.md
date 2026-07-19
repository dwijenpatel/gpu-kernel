---
type: Concept
title: Other platforms — AMD, Intel, and the accelerator fringe
description: ROCm/HIP, oneAPI/SYCL, and non-GPU accelerators, briefly — enough to place them on the map.
tags: [platforms, amd, intel]
timestamp: 2026-07-19T00:00:00Z
---

# AMD — ROCm / HIP

AMD's datacenter GPUs (MI300X: 192 GB HBM3 @ 5.3 TB/s — more memory
and bandwidth than H100) run **ROCm**, whose kernel language **HIP** is
a deliberate CUDA clone (`hipMemcpy` for `cudaMemcpy`; a `hipify` tool
ports source). Differences that bite kernel authors: **wavefronts**
are 64 threads on datacenter (CDNA) parts vs. 32 on NVIDIA/consumer
(RDNA), matrix hardware ("Matrix Cores" via MFMA intrinsics) has
different fragment shapes, and shared-memory ("LDS") banking differs —
so tuned kernels need retuning, not just recompiling. The historical
gap is software maturity (driver stability, library coverage, profiler
quality), narrowing since ~2023 under LLM demand; vLLM, Triton, and
FlashAttention now maintain ROCm backends. AMD is the credible second
source; kernel skills transfer nearly 1:1.

# Intel — oneAPI / SYCL

Intel's GPUs program via **SYCL** (an open Khronos C++ standard,
CUDA-like single-source model) under the **oneAPI** umbrella. Market
presence in ML remains small; SYCL matters partly as the
standards-track vision of portable kernel programming.

# Non-GPU accelerators (for the map's edges)

**TPUs** (Google), Trainium (AWS), Gaudi (Intel) are systolic-array
accelerators: mostly compiler-targeted (XLA), with lower-level access
(Pallas) only recently emerging — "kernel programming" there means
something different and narrower. Cerebras, Groq, SambaNova go further
into dataflow designs. They matter to this bundle only as contrast:
the GPU model — [SIMT hierarchy](/foundations/execution-model.md) +
programmer-managed [memory](/foundations/memory-hierarchy.md) — is the
one with a portable, human-practicable kernel craft, which is why it
keeps winning developer mindshare.
