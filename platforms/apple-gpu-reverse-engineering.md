---
type: Concept
title: Reverse engineering the Apple GPU — the community documentation effort
description: Why Apple's GPU ISA is undocumented, the projects that have reverse-engineered it (applegpu, Asahi Linux, metal-benchmarks, Rigel), and what remains dark.
tags: [platforms, apple, metal, reverse-engineering]
timestamp: 2026-07-19T00:00:00Z
---

# Why there is anything to reverse engineer

On NVIDIA, a kernel author can read the [PTX
manual](/platforms/nvidia-cuda.md), dump SASS, and see exactly what the
hardware executes. Apple publishes *none* of the equivalent layers. A
Metal kernel compiles to **AIR** (Apple Intermediate Representation, an
LLVM bitcode dialect), and the *driver* compiles that to the native ISA
of the **AGX** GPU family (per-generation: **G13** = M1, G14 = M2, G15
= M3, …) at pipeline-creation time. The native ISA, instruction
latencies, register file sizes, occupancy rules, and scheduling
behavior are all undocumented.

For kernel work this is not an academic gap. Without the ISA you
cannot: inspect what the compiler did to your hot loop, count registers
to reason about [occupancy](/subproblems/occupancy-and-latency-hiding.md),
know which instructions are fast, or predict when
[simdgroup_matrix](/subproblems/specialized-units.md) actually engages
special hardware. Every one of those questions has been answered — to
the extent it has — by community reverse engineering. Four efforts
matter.

# 1. Dougall Johnson's `applegpu` — the ISA itself

The foundational work (2021–): documentation, a disassembler, an
assembler, and an instruction emulator for the **G13 (M1)** ISA, built
by diffing compiler output and fuzzing instruction encodings against
hardware behavior. The generated ISA reference at
dougallj.github.io/applegpu is the closest thing to an "Apple SASS
manual" in existence. Findings include the execution model
(predication/conditional execution rather than a NVIDIA-style
divergence stack), 16-bit register halves, and the encodings of the
whole compute-relevant instruction set. The disassembler can be pointed
at native binaries extracted from Metal binary archives — giving Mac
kernel authors a rough equivalent of "reading the SASS," for M1-family
chips.

# 2. Asahi Linux — the full stack, as executable documentation

The Asahi project (2021–) reverse-engineered enough to write a
*complete open-source driver stack*: Alyssa Rosenzweig built the Mesa
compiler and OpenGL/Vulkan userspace for AGX, Asahi Lina the Rust
kernel driver, with Dougall Johnson on ISA. Key method: the **m1n1
hypervisor**, which boots macOS *under* instrumentation and logs every
command the real Apple driver sends to the GPU and its coprocessor
firmware — RE by wiretap rather than guesswork.

The result is the deepest form of documentation: a working compiler
whose source encodes the ISA, plus drivers conformant to OpenGL
4.6/OpenGL ES 3.2/Vulkan 1.4 and OpenCL 3.0 on M1/M2 — proof the RE is
essentially complete for those generations. Two caveats define the
current frontier: Rosenzweig stepped away from the project (announced
August 2025) after upstreaming that work, and **M3/M4 are a major
break** — ray tracing, mesh shaders, and dynamic caching came with
"myriad changes" to the ISA. Per the project's February 2026 progress
report, M3 ISA reverse engineering is underway (building on Johnson's
and TellowKrinkle's work) but not done. M1/M2 are well understood;
M3/M4 only partially, and dynamic caching's internals barely at all.

# 3. Philip Turner's `metal-benchmarks` — the microarchitecture numbers

Where applegpu answers "what instructions exist," metal-benchmarks
(2022–) answers "how fast is each": ALU latencies per instruction,
pipeline counts, cache sizes, register-file behavior, and occupancy
rules for M1/M2-generation GPUs, derived from careful microbenchmark
timing. Its most-cited finding: **simdgroup_matrix is not a tensor
core** — on these generations it executes in the existing FP32
pipelines, winning by reducing register pressure and improving ALU
utilization, not via a dedicated matrix datapath. That single fact
recalibrates expectations for Mac GEMM performance (see
[NVIDIA vs. Apple](/platforms/nvidia-vs-apple.md)). The same author's
metal-flash-attention demonstrated the payoff: RE-informed hand tuning
beating Apple's own MPS kernels.

# 4. Rigel (2026) — probing the newest, still-opaque layers

An academic entry showing the frontier has moved up the stack: the
Rigel paper (arXiv 2606.12765) characterized Metal 4.1's new
tensor/`cooperative_tensor` matmul path on the **M4 Max** using a
checksum-gated microbenchmark harness with throughput ceilings,
simdgroup_matrix comparisons, and per-power-rail attribution. Findings:
execution stays on the shader cores (still no dedicated matrix
datapath, no Neural Engine routing), accumulation is ≥FP32, the 8×8
fragment layout was reconstructed — and **FP8 (E4M3) matmul is
software-emulated**: half the bytes of FP16 but 0.94× its throughput, a
"memory-footprint feature, not a performance feature." Also directly
relevant to [fusion](/subproblems/fusion-and-launch-overhead.md):
hand-fused GEMM+bias+GELU beat the decomposed path by 6.5–12.9%. As the
authors note, on M4 the obstacle is no longer just an undocumented ISA
but deliberately opaque high-level primitives.

# Who is attempting applegpu-style ISA work on M3/M4/M5 (as of mid-2026)

**M3 (G15): yes — one active, credible effort.** Within Asahi Linux,
Alyssa Milburn ("noopwafel" — a hardware-security researcher known for
CPU instruction fuzzing; a different person from Alyssa Rosenzweig) and
Michael Reeves ("integralpilot") are reverse engineering the M3 GPU
ISA, explicitly building on dougallj's and TellowKrinkle's encoding
work. The February 2026 Asahi progress report says they have "already
made some progress on the myriad changes to the GPU ISA between M2 and
M3"; M3 graphics remain software-rendered, and ray tracing, mesh
shaders, and dynamic caching are the new territory. Because the goal is
a Mesa compiler backend, success would again produce
executable-documentation-grade coverage, not just notes. Separately,
TellowKrinkle's applegpu fork extended encodings toward G14/M2; the
mainline applegpu repo remains G13/M1-only.

**M4 (G16): no public applegpu-equivalent.** Nobody has published an
ISA disassembler/encoding map for M4. The closest work (Rigel, 2026)
deliberately stays at the API/microbenchmark level, and argues the
obstacle has shifted: Metal 4's tensor path is an opaque *high-level
primitive*, so ISA-level visibility alone wouldn't reveal fragment
layouts or emulation choices anyway. Asahi contributors discussed M3/M4
support strategy at FOSDEM 2026, but no M4 ISA artifacts exist yet.

**M5: nothing public.** The M5 generation adds "Neural Accelerators"
inside each GPU core — new matrix hardware that would be the single
most valuable RE target for ML kernel work on Mac — and as of mid-2026
there is no published ISA-level or even Rigel-style characterization.
(Adjacent but distinct: an M4 *Neural Engine* RE series exists — the
ANE is not the GPU.)

**Why the lag is structural.** The community RE pipeline is pulled by
Asahi's driver goal, which works one generation at a time and lost its
lead GPU developer in 2025; each Apple generation changes encodings
enough to require re-fuzzing from a working prior-generation model; and
the newest capabilities hide behind closed compiler primitives rather
than just undocumented encodings. Net: visibility currently trails
hardware by ~2–3 generations — itself a finding for
[the opportunity map](/next-steps.md): M4/M5 ISA and
Neural-Accelerator characterization is unclaimed territory.

# The method toolbox (recurring across all four)

- **Compiler-output diffing / encoding fuzzing** — flip bits, observe
  behavior (applegpu).
- **Hypervisor wiretapping** of the production driver (m1n1/Asahi).
- **Microbenchmark inference** — timing and power measurements against
  hypothesized hardware models (metal-benchmarks, Rigel).
- **Binary-archive extraction** — dumping driver-compiled native code
  for disassembly.

# State of play, summarized

| Layer | M1/M2 | M3/M4 |
|---|---|---|
| ISA encodings & semantics | Well documented (applegpu, Mesa) | Partial; in progress (Asahi, Feb 2026) |
| µarch numbers (latencies, caches, occupancy) | Good (metal-benchmarks) | Sparse; dynamic caching largely opaque |
| Matrix-op behavior | Understood (no dedicated datapath) | Probed at API level (Rigel); ISA level open |
| Firmware/driver interface | Working open driver | Not yet |

Implications for [the next phase](/next-steps.md): on M1/M2 we can
disassemble and reason at NVIDIA-like depth; on M3/M4 we inherit
Rigel's harness-style methodology — infer through microbenchmarks —
and should treat published µarch claims as hypotheses to re-measure.
The documentation asymmetry is itself an opportunity map: performance
left on the table tends to hide exactly where nobody can see.

# Citations

[1] [applegpu — Apple G13 GPU architecture docs and tools](https://github.com/dougallj/applegpu)
[2] [applegpu generated ISA reference](https://dougallj.github.io/applegpu/)
[3] [Dissecting the Apple M1 GPU series / Asahi GPU blog](https://alyssarosenzweig.ca/blog/asahi-gpu-part-n.html)
[4] [Asahi Linux Progress Report: Linux 6.19 (Feb 2026) — M3 GPU ISA work](https://asahilinux.org/2026/02/progress-report-6-19/)
[5] [metal-benchmarks — Apple GPU microarchitecture](https://github.com/philipturner/metal-benchmarks)
[6] [Rigel: Reverse-Engineering the Metal 4.1 Tensor Compute Path on the Apple M4 Max GPU (arXiv 2606.12765)](https://arxiv.org/abs/2606.12765)
[7] [Alyssa Rosenzweig — Wikipedia (project role, 2025 departure)](https://en.wikipedia.org/wiki/Alyssa_Rosenzweig)
[8] [TellowKrinkle's applegpu fork (G14/M2-direction encoding work)](https://github.com/TellowKrinkle/applegpu)
[9] [Inside the M4 Apple Neural Engine — RE series (ANE, not GPU)](https://maderix.substack.com/p/inside-the-m4-apple-neural-engine)
