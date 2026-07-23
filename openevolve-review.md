---
type: Concept
title: OpenEvolve reviewed — engine, the failed Metal-kernel example, and what it changes for us
description: Digest of the OpenEvolve repo (v0.3.2) and its mlx_metal_kernel_opt example (honest result — 3.2% SLOWER than MLX baseline); why that failure validates this project's design choices, what we adopt, and the Phase-3 decision it settles.
tags: [openevolve, evolutionary-search, alphaevolve, metal, mlx, phase3]
timestamp: 2026-07-23T17:00:00Z
---

Reviewed: `~/repos/openevolve` @ 411fb59 (v0.3.2, actively maintained,
55 test files, PR-per-fix discipline). Focus:
`examples/mlx_metal_kernel_opt` — the one public attempt at exactly
our task: evolving MLX Metal kernels on Apple Silicon with
`mx.fast.metal_kernel`, the same substrate we chose.

# 1. The engine (worth adopting)

OpenEvolve is a mature AlphaEvolve reimplementation, not a prototype:

- **Search**: per-island MAP-Elites (islands each have their own
  feature grid) + ring-topology migration + elite archive. Selection =
  70% exploitation (archive) / 20% exploration / 10% fitness-weighted.
- **Custom feature dimensions**: any metric key the evaluator returns
  can be a MAP-Elites dimension (raw continuous values; binning is
  internal). Defaults (`complexity`, `diversity` = code length + char
  diff) are meaningless for kernels — *replaceable, not baked in*.
- **Evaluator contract** (ours to own): a file exposing
  `evaluate(program_path) -> dict | EvaluationResult`, where
  `EvaluationResult` adds an **artifacts side-channel** — arbitrary
  text (compiler errors, per-shape breakdowns) rendered verbatim into
  the next generation's prompt. `combined_score` is the fitness key.
  Optional `evaluate_stage1/2/3` cascade with thresholds kills bad
  candidates cheaply (compile → quick correctness → full bench).
- **Parallelism**: ProcessPoolExecutor workers, each evaluating one
  candidate against a database snapshot; per-worker timeouts;
  checkpoint every N iterations with clean `--checkpoint` resume
  (survives overnight interruptions). SIGINT-safe shutdown.
- **LLM layer**: weighted ensemble; any OpenAI-compatible `api_base`
  (⇒ our local farm at `localhost:8090/v1` works out of the box);
  a `claude_code` CLI provider; per-model temperature/seeds.
- **Prompting**: diff-based evolution against `# EVOLVE-BLOCK` markers
  (or full rewrites), evolution history + top/diverse/migrant
  inspiration programs, template overrides per run, stochastic
  template variations.
- **Ops niceties**: evolution_trace JSONL (fits our telemetry
  discipline), Flask visualizer over checkpoints (morning analysis),
  early stopping, target-score exit.

Patterns from other examples worth copying: **chained two-phase runs**
(circle_packing broke a plateau by relaunching from phase-1's best
with a fresh config/prompt); AlgoTune's min-of-N timing with fresh
problem instances per trial (weaker than our paired interleaved
protocol, but same spirit).

# 2. The Metal-kernel example: an honest failure, fully instructive

What they did: evolve a custom GQA attention kernel (Qwen3-0.6B,
16:8 heads) via `mx.fast.metal_kernel`, fitness = end-to-end
`mlx_lm.generate` decode tok/s across 4 benchmarks, 25 iterations,
Gemini 2.5 flash/pro mutations.

**Result: best evolved kernel = 3.2% SLOWER than `mx.fast.sdpa`**
(from −11.5% at seed). The root README still advertises "2.8x on M1
Pro" — that number came from the *pre-fix* run in which the evolved
kernel was never actually applied in the benchmark subprocess. Their
own `EVOLUTION_ANALYSIS.md` is a candid post-mortem.

Failure anatomy (their analysis + our reading):

1. **Fitness signal buried in noise and Amdahl.** E2E tok/s of a
   0.6B model measures *everything but the kernel*: attention is a
   small slice of decode time at short KV, so even a 2× better kernel
   moves E2E single-digit %, while their measurement (3 subprocess
   runs, model reload each, baseline re-measured sequentially, no
   pairing) carries several % noise on a thermally-drifting laptop.
   They hunted a 5–15% target with a signal that can't resolve it.
   And each candidate cost ~10 minutes → 25 candidates total.
2. **Weak seed.** A naive 3-pass scalar kernel starting at −11.5%.
   The search spent its entire budget climbing back toward parity
   with a library kernel it was never given the source of.
3. **Hardest possible target.** `mx.fast.sdpa` is MLX's most
   hand-tuned kernel, attacked at the shape where it's strongest.
   No headroom measurement preceded target selection.
4. **Uninterpretable fitness.** `combined_score = perf×3 +
   memory_bonus + consistency_bonus + correctness_bonus +
   safety_bonus − error_penalty` ⇒ "2.96" — the LLM can't act on it
   and MAP-Elites selects on it. Their post-mortem's #1 proposal:
   adopt KernelBench-style direct speedup + fast_p — *which our
   design already adopted before reading this.*
5. **Default feature dimensions** (code length, char diff) — kernels
   differing by tiling strategy landed in the same cell; renamed
   variables looked "diverse."
6. **32% compile-failure rate** (bf16 traps), errors not fed back
   via the artifacts channel; no profiling/roofline feedback at all
   ("optimizing blind").

# 3. What this changes for our project

**The failure validates the design rather than threatening it** —
every failure cause is a choice we already made differently, from
measurement (Phase 0), rooflines (Phase 1), and target selection by
measured headroom (Phase 2):

| Their failure cause | Our standing counter |
|---|---|
| E2E fitness, 10 min/candidate, no pairing | micro-op fitness (ms), interleaved A/B tournaments, ±2% gate, burn-in; E2E only as nightly validation |
| Naive seed at −11.5% | seed = extracted MLX kernel sources (parity) + tensor-op kernels (94% of library, NA-capable) |
| Attacked MLX's best kernel | attack measured gaps: MoE decode 38–45% MBU at full-FFN granularity (corrected 2026-07-23 — see audit report), sdpa@4k 24–28% |
| combined_score kitchen sink | direct speedup ratio + fast_p scorecards (design §5.3) |
| Blind to bottlenecks | evaluator returns MBU / %-of-roofline per candidate — interpretable "you're at 31% of bandwidth" feedback |
| 2.8x claim from broken eval | adversarial verifier (fresh inputs, holdouts, cheat classes) gates every timing |

**Decision (settles the Phase-3 spike question): adopt OpenEvolve as
the orchestrator; own everything that made their example fail.** A
thin custom loop would re-implement islands, checkpointing, process
parallelism, prompt assembly, and trace logging for zero search-power
gain. The engine is sound; the example failed in the evaluator, seed,
target, and fitness — all user-supplied.

Integration plan (the revised 1-day spike):
- Wrap our harness/verifier as the evaluator: `evaluate_stage1` =
  compile + tiny-shape correctness (seconds), `evaluate_stage2` =
  full verifier + paired A/B vs incumbent, `combined_score` = median
  paired speedup vs seed baseline; per-shape table + compiler errors
  via **artifacts**; MBU/%-roofline as metrics.
- **Custom feature dimensions** from our metrics (e.g. pct_roofline
  tier, threadgroup size, uses-tensor-ops flag) instead of
  complexity/diversity.
- System prompt carries the census: rooflines, gather floor, SLC
  window, NA format table, and the recorded Metal-4 API traps
  (is_valid_element, `#pragma unroll`, uchar storage pointers,
  bf16 pitfalls).
- **Integration acceptance test:** *(revised during the spike — the
  planned "rediscover loop > gather_qmm" answer died when the paired
  harness showed that finding was a launch-overhead artifact; see the
  audit correction.)* Acceptance = pipeline mechanics verified
  end-to-end: seed scores ≈1.0 vs itself through the full path,
  broken candidates die in stage1 with errors fed back via
  artifacts, correct candidates rank by measured paired speedup,
  checkpoints resume. Any candidate >1.05× gets manual scrutiny.
- LLM: ensemble via `api_base`; frontier model as primary initially;
  measure whether farm fast-35B mutations are viable as a cheap
  majority engine (with ms-scale fitness, the LLM becomes the
  bottleneck — local mutations ⇒ hundreds of candidates/night, free).
- Seed-population injection (engine takes ONE initial program):
  chained runs from checkpoints (circle-packing pattern) and/or
  inspiration-block seeding; test programmatic `database.add` of
  extra seeds during the spike.

Risks the review adds: engine's fitness plumbing assumes a single
scalar (`combined_score`) — our multi-shape scorecard must collapse
to one number for selection (use fast_p-weighted or worst-shape
speedup; decide in spike). And OpenEvolve's own Metal example failing
means we should expect zero free wins from the tool: **the moat is
the evaluator + seeds + measured targets, which is exactly the part
we've spent three phases building.**
