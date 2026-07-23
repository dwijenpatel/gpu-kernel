---
type: Design
title: Project design — near-roofline LLM inference kernels for Apple Silicon
description: Ratified design for the M5/M4 GPU kernel optimization project — measure-first strategy with an evolutionary-search core, hardware plan, architecture, phases, and success criteria.
tags: [project, design, apple, m5, evolutionary-search]
timestamp: 2026-07-19T00:00:00Z
---

# 1. Goal

Build GPU kernels for LLM inference on Apple Silicon that approach
measured hardware limits, as the foundation of a local-inference
product. Primary workload: LLM coding assistants/agents — both
interactive decode and long-context prefill.

**Flagship success criterion:** Qwen3-Coder-Next-80B-A3B (or
successor-equivalent sparse-MoE coder), expert-streamed from SSD,
sustaining **≥10 tok/s overnight on a base M5 MacBook Pro (24 GB)** —
up from an estimated ~4-8 tok/s on current stacks.

**Supporting criteria** (each measured, not estimated):

- Fine-grained-MoE quantized GEMV ≥60% MBU on M5 (baseline: ~25-40%).
- E2E decode ≥1.5× vs. current llama.cpp/MLX for a 30B-A3B-class coder
  on M5.
- Prefill TTFT ≥2× vs. llama.cpp at 32k context on M5 via Neural
  Accelerator (`cooperative_tensor`) kernels.
- Every kernel family scored as % of measured roofline, with the
  measurement harness reproducing results within ±2% run-to-run.

Constraints: solo, full-time. Dev hardware: M5 MacBook Pro, 24 GB RAM,
512 GB SSD. No Mac mini purchase initially; rented M4 Pro (64 GB) mini
for target grading. See [platform context](/platforms/apple-silicon.md)
and [serving background](/model-serving/index.md).

# 2. Strategy

**Measure-first, evolutionary-search core, RE-on-demand.**

1. Establish measured rooflines (never vendor claims) per chip.
2. Audit existing stacks against them; search where the gap is widest.
3. Optimize via hardware-in-the-loop search (AlphaEvolve-style): human
   designs kernel templates, search spaces, and verifiers; the machine
   proposes and grades candidates on real hardware.
4. Reverse engineering is a *diagnostic scalpel* — used only when a
   kernel family plateaus unexplained below ~80% of roofline — never a
   prerequisite. (Rationale: fitness needs timing + correctness, both
   available through public Metal APIs; see
   [Apple GPU RE](/platforms/apple-gpu-reverse-engineering.md).)

The durable product asset is the **harness + verifier + search
pipeline**, which re-derives near-roofline kernels on each new chip
generation. Individual kernels are outputs; the pipeline is the moat.

# 3. Hardware plan

| Role | Machine | Use |
|---|---|---|
| Dev + primary search | M5 MBP 24 GB / 512 GB (owned) | All development; overnight search runs (00:00–08:00 via launchd + caffeinate); M5 census incl. Neural Accelerators |
| Target grading | Rented M4 Pro 64 GB Mac mini (~monthly, 24-48 h sessions) | M4-legacy kernel grading; 64 GB-class E2E benchmarks; rank-correlation validation |
| Future | M5 Pro/Max mini (deferred purchase) | Buy when prices normalize AND census data quantifies the gain |

Rules:

- **Interleaved A/B tournament timing is mandatory** on the laptop
  (candidate vs. incumbent alternated within the same thermal window,
  paired medians) — base-M5 in a 14" chassis throttles under sustained
  load; absolute timings drift, paired comparisons don't. Fans pinned,
  lid open, elevated.
- **macOS versions pinned** and matched between dev and rented machines
  (the driver is the compiler backend). OS updates are deliberate
  events followed by a re-grading run.
- Rented sessions are scripted batch jobs prepared in advance (Apple
  licensing imposes 24 h minimum leases; no ad-hoc bursting). Verify
  the provider actually stocks M4 Pro / 64 GB before committing.
- **Rank-correlation checks** each rental: if candidate rankings on M5
  and M4 Pro correlate highly for a kernel family, MacBook-side search
  is trusted for it; families that diverge get search time on rentals.

# 4. Targets

Two product platforms, one shared core:

- **M5+ (forward path):** decode kernels + NA `cooperative_tensor`
  prefill kernels.
- **M4 and earlier (install-base path):** same decode kernels;
  prefill falls back to `simdgroup_matrix`. Graded on rentals; lower
  priority than the forward path.

Kernel families, priority-ordered (from the
[gap analysis](/model-serving/where-kernels-matter.md) and session
findings):

| Priority | Family | Why |
|---|---|---|
| P0 | Fine-grained-MoE quantized GEMV + expert gather/dequant fusion | Largest measured gap (~15-40% MBU today on 512-expert models); the workload's core |
| P0 | NA prefill: `cooperative_tensor` GEMM + attention | Newest hardware, least software; llama.cpp doesn't use it at all |
| P1 | Decode attention + KV-cache quantization | Long-context agent sessions; KV pressure is the binding RAM constraint on 24 GB |
| P1 | Expert streaming: SSD→RAM cache policy, batched I/O, fused dequant-gather | Enables the flagship criterion; serial GPU→SSD→GPU pipeline is hardware-optimal (shared memory controller — no overlap) |
| P2 | Fusion epilogues (norms, rotary, residual, sampling) | Launch-overhead tail during decode |

Model targets for E2E: Qwen3.6-35B-A3B (in-RAM dev target, 73.4% SWE-bench),
Qwen3-Coder-Next-80B-A3B (streamed, flagship), gpt-oss-20b (baseline
comparison; already well-optimized), GLM-5.x-Air (rented 64 GB box
only). Non-target: GLM flagships / high-active-ratio MoE (stream
poorly; wrong shape for the niche); Kimi K3 (2.8T — exceeds the dev
SSD entirely; API-only relevance).

Watch list: Kimi-Linear-48B-A3B (~29GB Q4, KDA linear attention) as a
possible Phase-3/5 second streaming testbed covering the K3-style
linear-attention kernel family; any future small open K3-family
model ("K3-Linear" pattern) as a flagship-target candidate. K3's
architecture (896-expert fine-grained MoE + hybrid linear attention)
independently confirms the P0/P1 kernel-family choices.

# 5. Architecture

Six components, each independently testable:

1. **Measurement harness** (metal-cpp core). GPU timestamps via
   `MTLCounterSampleBuffer` + command-buffer start/end; kernel looped
   N× per buffer for sub-100 µs kernels; interleaved A/B tournaments;
   `powermetrics` rail sampling as secondary signal; outputs in
   absolute time AND % of measured roofline. v1 may bootstrap on MLX
   timing; v2 is raw metal-cpp for counter control.
2. **Verifier** (adversarial by design — treat as a security boundary
   against reward hacking; the Sakana AI-CUDA-Engineer incident is the
   cautionary reference). Fresh randomized inputs per eval; output
   buffers pre-poisoned with canaries; out-of-bounds guard regions;
   double-run determinism check; tolerance-band comparison vs. FP32/64
   reference; NaN/Inf probes; held-out shape suite never exposed to
   the search; GPU-hang watchdog with process isolation + auto-restart.
3. **Search orchestrator**: OpenEvolve (decided 2026-07-23 after
   repo review — see [OpenEvolve reviewed](/openevolve-review.md);
   its own Metal-kernel example failed at −3.2% vs baseline for
   reasons entirely in the evaluator/seed/target layer, which stays
   ours: micro-op paired-A/B fitness, measured-headroom targets,
   parity-or-better seeds, roofline feedback + compile errors via the
   artifacts channel, custom MAP-Elites feature dimensions).
   Candidate = MSL source string;
   compiled/launched via MLX `mx.fast.metal_kernel`. Search ladder,
   each rung productive on its own: (a) template autotuning over tile
   sizes/threadgroup shapes/unroll factors; (b) LLM-guided evolution
   over kernel source with population + tournament selection; (c)
   optional later: RL-tuned proposer. LLM proposer gets a context
   pack: this bundle, metal-benchmarks findings, applegpu ISA notes,
   MLX/llama.cpp Metal sources as exemplars (MSL is
   lower-training-data than CUDA; context compensates). Diverse top-N
   finalists retained per family, not just the winner (structural
   choices may rank differently on target chips). Campaign scorecards
   report KernelBench-style fast_p (fast_1, fast_1.5 over the audit
   task suite) alongside %-of-roofline (see
   [LLM-generated kernels](/llm-kernel-generation.md)).
4. **Roofline census suite.** Microbenchmarks for: sustained bandwidth
   (read/write/copy, working-set sweep), FP32/FP16 ALU,
   `simdgroup_matrix`, NA `cooperative_tensor` across formats
   (fp16/bf16/int8/fp8-if-real — on M4, fp8 was software-emulated per
   Rigel; M5's true format support is an open question this answers),
   plus SSD sequential/random read under GPU load (streaming track
   input). Likely the first public base-M5 GPU characterization —
   publish it.
5. **Baseline audit suite.** MLX, llama.cpp, MPS/MPSGraph at product
   shapes (the actual GEMV/GEMM/attention shapes of the target
   models), expressed as % of census rooflines. Output: ranked
   opportunity map that picks search targets. Re-run per OS update and
   per upstream release.
6. **Integration layer.** Kernels ship as a standalone Metal library +
   MLX custom-op bindings (llama.cpp backend patches optional/later);
   E2E benchmark harness (tok/s decode, TTFT at 4k/32k/128k, memory
   headroom) over the target models.

Repo layout: this design and future findings live as OKF concepts;
code in `harness/`, `verifier/`, `search/`, `census/`, `kernels/`,
`integration/` at repo root; every claim in docs traceable to a
census/audit run ID.

# 6. Phases and gates

Sequenced for a solo developer; later phases overlap earlier ones'
long-running searches. Durations are estimates, gates are not.

| Phase | Weeks (est.) | Work | Exit gate (measurable) |
|---|---|---|---|
| P0 Harness + verifier | 1-3 | Components 1-2 v1; launchd overnight scaffolding; **baseline farm**: Coder-Next-80B served locally (llama.cpp mmap-streaming) with per-request telemetry ([baseline-farm](/project/baseline-farm.md)) | A known kernel measured overnight, unattended, ±2% reproducibility; verifier catches 3 seeded classes of cheating kernel; farm operational with TTFT/tok-s/cache telemetry on real tasks |
| P1 M5 census | 3-6 | Component 4 on the MBP, incl. NA formats | Published rooflines with error bars; go/no-go data on NA quantized-input paths |
| P2 Baseline audit | 6-8 | Component 5 on M5; first rental session for M4 Pro baselines + 64 GB E2E baselines | Opportunity map: % roofline per family per chip; P3/P4 targets confirmed against it |
| P3 MoE decode campaign | 8-18 | Search ladder on P0-decode families; KV-quant kernels | MoE GEMV ≥60% MBU on M5; E2E Coder-30B decode ≥1.5× vs. llama.cpp; rank-correlation ≥0.9 M5→M4 Pro or family flagged for rental search |
| P4 NA prefill campaign | 14-22 (overlaps P3) | `cooperative_tensor` GEMM/attention; fusion epilogues | TTFT ≥2× vs. llama.cpp at 32k ctx on M5 |
| P5 Streaming | 18-26 | Component 6 streaming engine (flash-moe-informed); cache policy + I/O scheduling + fused dequant-gather | **Flagship: streamed 80B-A3B ≥10 tok/s sustained overnight on the MBP** |
| P6 Legacy + productization | 24-28 | M4-path grading via rentals; packaging per §9 (one-command server), docs, repro benchmarks | Kernel library + benchmark report demonstrating supporting criteria on both chip targets |

Standing decision points: buy M5 Pro/Max mini when P1+P2 data
quantifies the gain and prices normalize; escalate to ISA-level RE
only on the plateau rule (§2.4).

# 7. Risks

| Risk | Severity | Mitigation |
|---|---|---|
| Reward hacking of the grader | High — will happen, not might | Verifier is a first-class component with its own test suite of seeded cheating kernels; held-out shapes; determinism checks |
| Laptop measurement noise drowns 2% signals | High | Interleaved A/B pairing (mandatory); paired medians; significance gates before candidates advance |
| Driver-compiler ceiling caps source-level search (~85-95% of hand-asm equivalent) | Medium | Accept for product purposes; plateau rule triggers targeted RE; binary-archive diffing vs. M1/M2 known encodings |
| Apple ships better kernels (WWDC/MLX updates) eroding any single kernel's edge | Medium | The pipeline-as-moat premise; re-audit per release; product value concentrated in under-served areas (fine-grained MoE, streaming) |
| OS update changes compiler, invalidating tuned kernels | Medium | Pinned OS; re-grade ritual per update; search re-runs are automated and cheap by design |
| LLM proposer weak at MSL | Medium | Context pack; template rungs of the ladder don't need the LLM at all |
| 24 GB RAM blocks E2E dev iteration | Low | Synthetic-shape kernel work unaffected; small-MoE local E2E; streaming track doubles as dev tool; rentals for 64 GB numbers |
| Rented M4 Pro 64 GB availability | Low | Multiple providers (MacStadium, Scaleway, others); verify before phase P2 |
| Solo bus-factor / scope creep | Medium | Phase gates are hard stops for re-scoping; P2's opportunity map may legitimately delete planned work |

Budget (recurring): LLM API for the proposer (est. low hundreds
$/month during campaigns), rentals (~$50-250/month), electricity.

# 8. Non-goals

- Upfront ISA reverse engineering of M5 (plateau-triggered only).
- Portability beyond Apple Silicon (no Triton backend, no Vulkan).
- Training/backward-pass kernels.
- Dense-model decode optimization (headroom ~1.3×; not the niche).
- High-active-ratio MoE streaming (GLM-flagship class).
- Multi-user batched serving (single-user local inference is the
  product).

# Citations

[1] [Session research: model/performance baselines](/log.md) — estimates in §1/§4 derive from July 2026 web research; all are Phase-2 verification targets, not facts.
[2] [Rigel: RE of the Metal 4.1 tensor path on M4 Max](https://arxiv.org/abs/2606.12765) — census methodology template; fp8 emulation finding.
[3] [flash-moe](https://github.com/Anemll/flash-moe) — streaming architecture reference; memory-controller serialization finding.
[4] [metal-benchmarks](https://github.com/philipturner/metal-benchmarks) — µarch numbers for context pack.
[5] [Exploring LLMs with MLX and the Neural Accelerators in the M5 GPU (Apple)](https://machinelearning.apple.com/research/exploring-llms-mlx-m5) — NA prefill speedups (3.3-4.1× TTFT vs M4), decode +19-27%.
[6] [AlphaEvolve (DeepMind)](https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/) — search-loop pattern.
[7] Sakana AI CUDA Engineer incident (Feb 2025) — reward-hacking cautionary reference for verifier design.

# 9. Positioning & distribution

**Positioning.** This project builds the measurement-and-search
pipeline that produces near-roofline LLM kernels for Apple Silicon —
with MLX as the primary substrate, first beneficiary, and public
proving ground — plus the streaming capabilities MLX does not have.
"Optimize MLX for M5" describes one delivery vector, not the asset:
the pipeline is framework-agnostic and re-derives kernels per chip
generation and per framework version.

**Upstream-vs-keep policy** (decided per win, explicitly, never by
default):

- **Upstream** commodity kernel wins — ops MLX/llama.cpp would
  eventually fix anyway (e.g. gather_qmm-class regressions, generic
  op speedups). Channel: MLX/llama.cpp PRs. Purpose: reach (users get
  faster silently via Ollama/LM Studio/MLX updates), credibility, a
  public benchmark trail. Value capture ~0 by design.
- **Keep** the differentiators: the expert-streaming engine and cache
  policy, KV-quant integrations, the harness/verifier/search pipeline
  itself, and fastest-path integrations. These carry the product.

**Adoption paths** (target persona: M5 MacBook owner who wants local
models faster and larger-than-RAM models at acceptable speed; will
not clone repos or compile anything):

| Path | Artifact | Friction | Value capture | Serves |
|---|---|---|---|---|
| 1 Invisible | upstream PRs | zero (app updates) | ~0 (credibility) | "faster" |
| 2 **One-command server** (Phase-6 target) | brew-installable binary: pulls model, streams >RAM MoE, serves OpenAI API + web UI | one command | full | ">RAM models" + bundles kernels |
| 3 Dev library | published custom-op package (uv add) | low, devs only | indirect | mlx-lm developers |
| 4 Polished app | .dmg / menu bar / model manager | lowest for consumers | full | later, if thesis proves |

Path-2 rationale: speaking the OpenAI API inherits every existing
client (Open WebUI, editors, scripts) — no front-end to build; it is
the productized farm rig, and Ollama's proven adoption playbook. The
differentiator (big models on small Macs) is the acquisition hook;
bundled kernel speedups are the retention.

**Onboarding constraint:** the ~50GB model download is the real
adoption cliff for >RAM models — the Path-2 tool must own resumable
model fetching (ollama-pull-style); streaming makes
usable-before-fully-downloaded plausible later.

# 10. Current artifacts — what people use today to host models locally

The landscape our artifacts enter. "Engine" = runs the model;
"wrapper" = packages an engine for humans; "front-end" = talks to an
engine over an API.

| Artifact | What it is | Relation to this project |
|---|---|---|
| **llama.cpp** | The C/C++ inference engine behind most local AI; defines the GGUF format; ships `llama-server` (OpenAI-compatible) and `llama-bench`. Metal backend, huge install base, our farm runs on it. | Audit baseline; upstream channel for commodity wins; its Metal MoE/streaming weaknesses are our opportunity |
| **Ollama** | The dominant consumer wrapper (CLI + background service + model registry, `ollama pull/run`). Historically llama.cpp inside; added an MLX engine path in 2026. | The adoption playbook Path 2 imitates; reach target via upstreamed engine wins |
| **LM Studio** | Desktop GUI app bundling both llama.cpp and MLX engines; model browser, chat UI, local server mode. | Same reach story as Ollama; Path-4 UX reference |
| **MLX + mlx-lm** | Apple's open ML framework (arrays, Metal kernels, unified-memory-native) and its LLM layer (`mlx_lm.generate/serve`, HF model conversions). First to use M5 Neural Accelerators. | Primary substrate: audit target, kernel seed source, custom-op integration layer, upstream channel |
| **MPS / MPSGraph** | Apple's closed pre-built Metal kernel library; what PyTorch's `mps` device calls. | Roofline audit reference only; not a channel (closed) |
| **PyTorch (mps)** | Research/training framework with Metal backend; rarely used for serving on Mac. | Out of scope |
| **vLLM (Mac/MLX ports)** | Server-grade engine (continuous batching, PagedAttention) with emerging Mac/MLX ports; multi-user oriented. | Watch item; our niche is single-user, but its scheduler ideas apply |
| **flash-moe** | Niche C/Metal research engine streaming giant MoE models from SSD (209GB on 48GB RAM). | Closest prior art for the streaming track; architecture reference and the benchmark to beat |
| **Core ML** | Apple's closed deploy-to-ANE/GPU compiler for app-embedded models. | Not kernel-accessible; out of scope |
| **Front-ends** (Open WebUI, editor plugins, aider, etc.) | Clients that speak the OpenAI API to any local server. | Inherited for free by Path 2's OpenAI-compatible server |

Reading of the field: consumer mindshare belongs to the wrappers
(Ollama, LM Studio); engine truth lives in llama.cpp and MLX; nobody
owns ">RAM models on consumer Macs" — flash-moe proved it possible,
no mainstream artifact ships it. That's the seam Path 2 enters
through.
