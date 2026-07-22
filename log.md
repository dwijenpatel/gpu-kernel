# Bundle Update Log

## 2026-07-22
* **Update**: Design §9 added — positioning ("pipeline, not MLX tuning"), explicit upstream-vs-keep policy (upstream commodity wins for reach/credibility; keep streaming engine, cache policy, and the search pipeline), and the four adoption paths with the one-command OpenAI-compatible server as the Phase-6 packaging target.
* **Update**: Metal 4 toolchain verified (Xcode 26.6 + Metal Toolchain 17F109; -std=metal4.0 compiles). NA quantized/fp8 probe (harness v2, metal-cpp) unblocked — next build item after tonight's audit sweep.
* **Creation**: Phase 2 audit suite implemented (`audit/`: GGUF-extracted product shapes, MLX op audit vs rooflines, llama-bench E2E wrapper w/ MBU scoring; `census/`: SLC fine sweep + throttle curve; night orchestrator). Smoke findings: fine-grained MoE decode ~33%% MBU with MLX gather_qmm WORSE than naive loop at tiny expert shapes; gpt-oss chunky experts ~64%%; prefill ~70%% of NA ceiling; llama-bench cross-validates farm telemetry within 2.5%%. Xcode 26.6 installed, license acceptance pending.
* **Creation**: [M5 census report](/project/m5-census.md) — overnight 3-round census PASSED stability; headline: M5 Neural Accelerators confirmed as real matrix hardware (15.4 TFLOPS fp16 = 3.6x measured ALU ceiling; Rigel found none on M4). Peak bandwidth 120GB/s (model assumption exact), gather floor 7GB/s, write cap 85GB/s, ridge 128 FLOP/byte; flash-moe SSD serialization does not reproduce on base M5.

## 2026-07-21
* **Creation**: Phase 1 census suite implemented (`census/`: bandwidth by access pattern + working set, ALU FMA throughput/latency, matmul ceilings incl. simdgroup-vs-MLX/NA comparison, SSD-under-GPU-load contention, night orchestrator). All smoke tests pass; smoke already caught a page-cache leak in the SSD probe (fixed with F_NOCACHE on write). First hints: base-M5 ALU ~3.4+ TFLOPS fp32, gather collapses to ~17GB/s, SSD/GPU contention confirmed both directions.
* **Creation**: Digested KernelBench + follow-up literature into [LLM-generated kernels](/llm-kernel-generation.md); adopted fast_p into the design's campaign scorecards; confirmed no Metal-targeting benchmark exists (gap = opportunity).
* **Creation**: [Phase 0 gate report](/project/phase0-report.md) — PASSED. Overnight 90-cycle run: copy/GEMM probes within ±2% (one launch-cycle outlier, burn-in rule adopted); sustained M5 bandwidth 126.6 GB/s. Phase 1 (census) begins.

## 2026-07-20
* **Update**: Phase 0 — overnight-reproducibility runner + analyzer added; protocol iterated after gate failure: fixed-iteration warmup gave 36% cycle drift (GPU DVFS after idle gaps), time-based warmup (1.5s) brings it to <=2%. 4-cycle smoke test PASSES the ±2% gate; full overnight run pending.
* **Update**: Measured the full RAM-vs-speed dial curve for the 35B (N=0..48 expert layers on CPU, no-mmap): RAM linear at ~0.36GiB/layer to a 2.9GiB floor; speed ~0.4-0.5 tok/s per layer, no cliffs. Details in [baseline farm](/project/baseline-farm.md).
* **Update**: Added `lean` tier after measuring the RAM/speed dial — finding: llama.cpp-Metal wires the whole mmap'd model regardless of --n-cpu-moe; --no-mmap+n-cpu-moe 32 gives 19.1 tok/s at ~5.7GiB wired (no sysctl). Full sweep in [baseline farm](/project/baseline-farm.md).
* **Update**: fast tier live under wired_limit=19456 — measured decode 32.6 tok/s, TTFT 723ms; 20G wired/5% free (edge of daytime comfort). Baselines now logged for day and fast tiers.
* **Creation**: Phase 0 started — measurement harness v1 (`harness/`: loop-N timing, interleaved A/B tournament, bandwidth probe) and adversarial verifier v1 (`verifier/`: fresh-random inputs, tolerance, NaN/Inf, determinism, holdout shapes). Verifier gate passes: 4/4 seeded cheat classes caught, honest kernel passes. First M5 measurement: naive copy kernel reaches 117.6 GB/s @512MB (77%% of 153GB/s spec, llama-server resident). Repo is now a uv project (mlx 0.32.0).
* **Update**: Added `day` tier (gpt-oss-20b) + memwatch.sh; first measured M5 baseline logged — decode 41.0 tok/s, TTFT 678ms ([baseline farm](/project/baseline-farm.md)). Wired-limit and 80B setup deferred per operator.
* **Update**: Kimi-family assessment — K3 (2.8T) marked non-target; Kimi-Linear-48B-A3B and future small K3-family models added to the [design](/project/design.md) watch list; K3 architecture noted as confirmation of P0/P1 kernel families.
* **Update**: Small-coder investigation — Qwen3.6-35B-A3B (73.4% SWE-bench, 17.7GB IQ4_XS) added as the farm's in-RAM `fast` tier and new E2E dev target in the [design](/project/design.md); 80B remains deep tier/flagship.
* **Creation**: Bootstrapped the [baseline farm](/project/baseline-farm.md) — llama.cpp + Qwen3-Coder-Next-UD-Q4_K_XL, farm.py telemetry client, CLAUDE.md session guide; added to Phase 0 in the [design](/project/design.md).

## 2026-07-19
* **Creation**: Added [performance model](/project/performance-model.md) — modeled per-kernel and E2E speedup estimates (decode ~2-2.5x, TTFT ~2.5-4x) as Phase 1-2 verification targets.
* **Creation**: Ratified [project design](/project/design.md) — near-roofline LLM kernels for M5/M4 via measure-first strategy + evolutionary search; flagship criterion: streamed 80B-A3B coder ≥10 tok/s overnight on base M5/24GB.
* **Update**: Expanded [Apple GPU reverse engineering](/platforms/apple-gpu-reverse-engineering.md) with a section on who is attempting ISA-level RE for M3/M4/M5 (Asahi M3 effort by Milburn/Reeves; no public M4/M5 equivalents).
* **Update**: Added [Apple GPU reverse engineering](/platforms/apple-gpu-reverse-engineering.md) — the applegpu/Asahi/metal-benchmarks/Rigel efforts, methods, and state of play per chip generation (web-researched, cited).
* **Initialization**: Created the bundle: [root index](/index.md), foundations (5 concepts), subproblems (6 concepts), model-serving (3 concepts), platforms (5 concepts), [glossary](/glossary.md), and [next-steps roadmap](/next-steps.md) for the Apple Silicon deep dive.
