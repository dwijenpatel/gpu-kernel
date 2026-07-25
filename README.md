# Near-roofline LLM inference kernels for Apple Silicon

Measurement-first toolkit for pushing local LLM inference on Apple
M-series GPUs toward the hardware's actual limits: a drift-immune
timing harness, an adversarial correctness verifier, a hardware census
suite, an efficiency audit of today's serving stack, and an
evolutionary (AlphaEvolve-style) kernel-search pipeline that breeds
custom Metal kernels against real-hardware fitness — all developed and
run on a single base-spec M5 MacBook Pro (24 GB).

## The problem

When an LLM generates text it produces one token at a time, and each
token requires reading essentially all of the model's active weights
from memory. Generation speed is therefore a **memory-bandwidth**
problem: a GPU that can stream 120 GB/s can generate tokens exactly as
fast as it can move weights. The software that does the streaming is
built from **GPU kernels** — small programs run by thousands of GPU
threads at once — and kernel quality decides how much of the paper
bandwidth you actually get.

Measured on this machine, the mainstream stacks (llama.cpp, Apple's
MLX) run the operation that dominates Mixture-of-Experts decode at
**38–45% of measured memory bandwidth**. Kernel-level efficiency
predicts end-to-end tokens/sec almost 1:1 here, so that gap is
directly user-visible speed left on the table. Closing it — and
eventually serving models *bigger than RAM* at usable speeds — is the
goal.

## Why this is hard on Apple hardware: the documentation void

On NVIDIA you can read the PTX manual, dump SASS, and see exactly what
the hardware executes. **Apple publishes none of the equivalent
layers.** A Metal kernel compiles to AIR (an LLVM bitcode dialect),
and the *driver* compiles that to the native ISA of the AGX GPU family
at pipeline-creation time. The instruction set, instruction latencies,
register file sizes, occupancy rules, cache behavior, and scheduler
are all undocumented. You cannot inspect what the compiler did to your
hot loop, and the newest capabilities (Metal 4's tensor ops, M5's
"Neural Accelerators") hide behind opaque high-level primitives.

Everything known publicly comes from community reverse engineering:

- **`applegpu`** (Dougall Johnson, 2021–): the foundational ISA work —
  disassembler, assembler, emulator, and encoding documentation for
  the M1-generation GPU, built by diffing compiler output and fuzzing
  instruction encodings against hardware. The closest thing to an
  "Apple SASS manual" that exists — for M1 only.
- **Asahi Linux** (2021–): reverse-engineered enough to ship a full
  open driver stack (Mesa compiler, Rust kernel driver), largely via
  the m1n1 hypervisor, which boots macOS under instrumentation and
  wiretaps every command Apple's driver sends the GPU. M1/M2 are
  essentially solved as "executable documentation"; M3 ISA work is in
  progress; the project lost its lead GPU developer in 2025.
- **`metal-benchmarks`** (Philip Turner, 2022–): the microarchitecture
  numbers — per-instruction latencies, cache sizes, occupancy rules —
  inferred from microbenchmark timing. Signature finding:
  `simdgroup_matrix` on M1/M2 is *not* a tensor core; it runs on the
  regular FP32 pipelines.
- **Rigel** (2026, arXiv 2606.12765): characterized Metal 4's tensor
  path on M4 Max at the API level — still no dedicated matrix
  datapath on M4, and FP8 matmul is software-emulated.

Two distinct efforts get conflated here, and the difference matters.
**ISA-level** work (`applegpu`, Asahi) decodes instruction encodings
because a compiler backend must emit machine code; that is the
multi-year, generation-by-generation effort, and it does trail the
hardware by 2–3 generations. **Behavioural** work (`metal-benchmarks`,
Rigel, and independent A19/M5 Neural-Accelerator benchmarks) decodes
nothing and recovers what it needs by microbenchmark. Anyone writing
Metal kernels — this repo included — needs only the second.

This repo's census is in that second tradition, and is **not** the
first look at M5's matrix units: independent benchmarks of the A19/M5
Neural Accelerators and Apple's own MLX writeup predate or parallel it.
What it adds is a check and an engineering result. The check: our
15.4 TFLOPS fp16 matmul figure agrees to ~3% with published A19
per-core numbers scaled to this chip's core count (1.50 TFLOPS/core ×
10 cores = 15.0), which is the first independent corroboration this
project has had. The engineering result: the full tensor-op path is
drivable from `mx.fast.metal_kernel`, bit-exact against `mx.matmul`,
so evolved kernels can target the new silicon with no framework
rebuild. Also measured: int8 at 18.6 TFLOPS (*above* the fp16 figure),
native packed-4-bit operands, and no fp8 anywhere in the toolchain.

A defect the cross-check caught, now fixed: the shader-ALU comparison
point was measured with **scalar** half FMAs and read 4.3 TFLOPS, an
fp32:fp16 ratio of 1.23 where Apple's shaders do fp16 at roughly twice
fp32 given packed operands — i.e. it measured the scalar issue rate,
not the ceiling. Re-run with packed `half2` (`census/alu.py`,
2026-07-25) it measures **6.1 TFLOPS**, a 1.77× ratio, and lands within
5% of the same A19-scaled prediction. The matmul-vs-shader gap is
therefore **2.5×**, not the 3.6× the broken probe implied.

The methodological consequence of the void: **measure everything,
trust nothing**. There are no docs to be right or wrong about; the
hardware itself is the only oracle. That principle shaped every
component here.

## The approach: hardware-in-the-loop evolutionary search

Rather than hand-crafting kernels for months against an undocumented
target, the pipeline generates candidate kernels (LLM-proposed
mutations over seed implementations), measures each on the real
hardware, keeps winners, and breeds the next generation
([OpenEvolve](https://github.com/codelion/openevolve) as orchestrator).
This only works if the fitness signal is trustworthy, so most of the
engineering here is measurement integrity:

- **Paired interleaved A/B timing** — candidate and baseline alternate
  within the same seconds, so thermal drift and GPU clock (DVFS) state
  cancel in the ratio. (Naive benchmarks on a laptop drift 36%
  run-to-run; this harness reproduces overnight to ±2%.)
- **Adversarial verifier** — every candidate faces fresh random
  inputs, fp32-reference tolerance checks, determinism double-runs,
  and holdout shapes never exposed to the search. Seeded with four
  classes of deliberately cheating kernels; catches all four.
- **Champion defense** — any would-be new best must reproduce its win
  in a longer fresh run before being crowned (kills winner's-curse
  promotions; demonstrated live in the first pilot run).
- **Cascaded evaluation** — compile + tiny-shape gate in seconds
  before any real GPU time; compiler errors and per-shape roofline
  feedback flow back into the next generation's prompt.
- **Everything logged** — every candidate's results (including
  failures) land in `telemetry/` as JSONL.

## What's been established so far

| Result | Number |
|---|---|
| M5 sustained bandwidth (census) | 120.4 GB/s (153 spec) |
| M5 shader fp16 ceiling | 6.1 TFLOPS packed `half2` (scalar-half probe read 4.3 — see caveat above) |
| Random-gather floor | ~7 GB/s (access pattern is everything) |
| M5 Neural Accelerators | real matrix hardware: 15.4 TFLOPS fp16 = 2.5× the shader path (6.1 TFLOPS packed fp16); both agree with scaled A19 figures to 3% / 5%; int8 18.6 TFLOPS; native packed-int4 operands; no fp8 |
| NA reachability | full tensor-op path usable from `mx.fast.metal_kernel` (bit-exact vs `mx.matmul`) — no framework rebuild needed |
| MoE decode efficiency today (MLX path) | 38–45% of bandwidth roofline |
| Prefill efficiency today | 87–89% of NA ceiling (near-optimal; deprioritized) |
| Thermal throttling under sustained load | none (20 min flat on a 14" chassis) |
| First fused custom kernel (hand-written seed, 2 dispatches, in-kernel Q4 dequant) | 1.09× vs MLX baseline, correct on holdout shapes |
| Search pipeline | end-to-end proven with a local LLM as mutation engine (zero API cost) |

One negative result worth as much as the positives: a deliberate
GPU-hang experiment established that **macOS has no effective
containment for a wedged compute kernel** — firmware lockup detection
takes minutes, killing the submitting process does not reclaim the
command buffer, and the machine ultimately froze (WindowServer starved
six minutes later). The pipeline is therefore prevention-first:
candidates are statically screened for non-terminating constructs
before compilation, and a dead-man switch halts all GPU work for the
run the moment any evaluation times out.

## Repo layout

| Path | What it is |
|---|---|
| `harness/` | Timing: loop-N, DVFS-aware warmup, paired interleaved A/B tournaments |
| `verifier/` | Adversarial correctness verifier + seeded-cheat test suite |
| `census/` | Hardware characterization: bandwidth by access pattern/working set, ALU ceilings, matmul/NA ceilings (`na_probe.py`), SLC sweep, throttle curve, SSD-under-load |
| `audit/` | Efficiency audit of today's stack at real model shapes (GGUF-extracted), plus llama.cpp E2E cross-validation |
| `evolve/` | Evolutionary kernel campaigns (OpenEvolve config, safety-wrapped evaluator, seed kernels). First target: the MoE expert-FFN block |
| `tools/llm-farm/` | Local model serving tiers + per-request telemetry client |
| `telemetry/` | Raw measurement data: census, audit, per-candidate evolution logs |

Nightly suites are launched as `uv run python -m census.run_night` /
`-m audit.run_night`; campaign launch lines are documented in
`evolve/moe_ffn/README.md`.

## Status / roadmap

Pipeline built, safety layer in place, first overnight evolution
campaign pending. Target: MoE decode from ~40% to 60–70% of bandwidth
(≈1.3–1.8× end-to-end local code generation), then the same pipeline
pointed at attention decode (24–54% today), then the streamed
larger-than-RAM serving path.

*Research notes, design documents, and the knowledge base backing this
work are maintained privately alongside this repo and are not part of
the tracked artifact.*
