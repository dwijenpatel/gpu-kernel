---
type: Report
title: Phase 2 audit — where today's stack loses bandwidth (ranked opportunity map)
description: Phase 2 overnight audit results (2026-07-23, 3 rounds) — MLX op MBU/MFU vs measured rooflines for the three product models, llama.cpp E2E cross-validation, SLC cliff localization, 20-min throttle curve. Closes Phase 2; ranks the kernel campaigns.
tags: [project, audit, m5, mbu, moe, opportunity-map]
timestamp: 2026-07-23T09:00:00Z
---

Data: `telemetry/audit.csv` 2026-07-23 00:44–02:39, unattended,
wired_limit 19456 (all three llama.cpp tiers ran). Burn-in discarded.
Rooflines from the [census](/project/m5-census.md): 120.4 GB/s BW,
15.4 TFLOPS fp16 NA.

# Headline: decode runs at a quarter to a third of the machine

Fine-grained MoE decode — the op that *is* decode for both campaign
models — sustains **26–37% MBU** in MLX, and llama.cpp E2E lands in
the same band (fast-35b tg128 = **31.6% MBU**). The kernel-level
number predicts the E2E number almost exactly: decode is
expert-weight-streaming-bound, so MoE kernel MBU gains should
translate ~1:1 to tok/s. Meanwhile gpt-oss's chunky experts hit 70%
on the *same kernel* — the hardware can stream ~2× better when reads
are contiguous-enough. That gap is the product opportunity.

# Cross-round stability

19 of 21 probes reproduce within ≤7% across 3 rounds (most ≤4%).
Two flags: qwen35b `moe_dec_loop` r1 (39.0 GB/s, warm off burn-in)
vs r2/r3 consensus (31.7, after 45-min idles + 1.5s warmup) — a
21% spread that is a warm-vs-cold-cache effect on the smallest-expert
model, not noise (r2 and r3 agree to 0.1%); consensus values used
below. gpt-oss `moe_dec_loop` drifted up monotonically (76.5→84.8,
10%). Everything else is tight.

# MLX op audit (% of measured roofline, r2/r3 consensus)

| probe | qwen35b | coder80b | gptoss20b | roofline |
|---|---|---|---|---|
| moe_dec_loop | **26%** | **37%** | 70% | BW |
| moe_dec_gather (`gather_qmm`) | 19% | 22% | 49% | BW |
| attn_proj_dec | 35% | 35% | 45% | BW |
| sdpa_dec 4k KV | 28% | 29% | 24% | BW |
| sdpa_dec 32k KV | 54% | 54% | 49% | BW |
| prefill_qmm 512 | 72% | 70% | 75% | NA 15.4T |
| prefill_qmm 2048 | **87%** | **87%** | **89%** | NA 15.4T |

Confirmed across all 3 rounds: **`gather_qmm` is *slower* than a
naive per-expert loop at every fine-grained shape** (qwen 19% vs 26%,
coder 22% vs 37%, even gpt-oss 49% vs 70%). mlx-lm's MoE layers route
through `gather_qmm`, so upstream is leaving 30–70% on the table at
these shapes — both an easy first PR and evidence the seed population
should include the loop formulation.

# llama.cpp E2E (llama-bench, 3 reps)

| tier | pp2048 tok/s | tg128 tok/s | decode MBU | farm telemetry |
|---|---|---|---|---|
| day-20b | 941 | 44.8 | 63% | 41.0 (server −8%) |
| fast-35b | 849 | 38.4 | 32% | 32.6 (server −15%) |
| lean-35b | 387 | 24.2 | 20% | 19.1 (server −21%) |

First fast-35b bench datapoint (wired limit was set). llama-bench ≥
farm numbers as expected (no HTTP/sampling overhead); gap grows with
the CPU-offload tier. E2E MBU matches the MLX MoE kernel MBU per
model — the cross-validation Phase 2 needed.

# SLC localization (random gather vs working set)

Gather holds **~29.5 GB/s while SLC-resident** (≤6MB), falls across
8–16MB, plateaus ~17–18 GB/s in DRAM (24–96MB), and heads toward the
census 7 GB/s floor by 128MB (12.8). So: SLC-resident random access
is **~4× the DRAM gather floor**. Cliff localized to a ~6–16MB
effective SLC window for gather traffic. Copy is launch-overhead-bound
below ~32MB and saturates by 128MB (115 GB/s). Consequence: an
expert-cache policy that keeps hot experts in an SLC-sized footprint
gets 4× on the scattered reads the streamed 80B path must make.

# Throttle: none

20 minutes of continuous 256MB copies: every 30s window in
120.8–121.0 GB/s (spread 0.14%). The 14" chassis does not throttle at
sustained full-bandwidth GPU load on AC. Overnight evolutionary search
on this laptop is thermally clean — fitness measurements won't decay
across a night.

# Ranked opportunity map (Phase 3+ campaigns)

> **CORRECTION (2026-07-23, Phase-3 spike):** items 1–2 as first
> written conflated op granularity with formulation. The audit's
> single-projection micro-ops made `gather_qmm` look worse than a
> per-expert loop (19–22% vs 26–37%), but the single-gather call was
> *launch-overhead-bound*, not bandwidth-inefficient. Re-measured at
> the real op granularity (full expert-FFN block, gate/up/silu·mul/
> down + routing weights, paired order-alternating A/B): the
> gather_qmm path reaches **45.7 GB/s (38% MBU) qwen35b / 54.2 GB/s
> (45%) coder80b**, and the loop formulation LOSES to it (0.77×),
> as does per-expert gather (0.53×) and gate‖up fusion (1.02×, a
> wash). Item 2 is withdrawn — do NOT report upstream. Item 1's
> baseline is 38–45% MBU, so the campaign target ≥60–70% ≈
> **1.3–1.8× decode**, and the remaining lever is a fused custom
> kernel (one weight pass for all three projections), not MLX-op
> recombination. E2E MBU (fast-35b 32%) < op MBU (38%) — the gap is
> non-FFN overheads, consistent.

1. **MoE decode, fine-grained experts** (corrected baseline: 38–45%
   MBU at full-FFN granularity → target ≥60–70% ≈ 1.3–1.8× decode):
   still the E2E lever for both product models; gpt-oss 70% on the
   same silicon shows the ceiling is real. **First campaign —
   confirmed.**
2. ~~**`gather_qmm` regression** — upstream-reportable~~ *withdrawn;
   see correction above. The measured artifact was per-call dispatch
   overhead at micro-op granularity.*
3. **sdpa decode** (24–29% @4k, ~54% @32k): the long-context agent
   lever; KV reads are contiguous so ≥70% should be reachable; 4k
   case likely launch/occupancy-bound, different fix than 32k.
4. **attn_proj GEMV** (35–45%): every token, every model; dense
   batch-1 GEMV should sit ≥80% MBU.
5. **Prefill** (87–89% @2048): near NA ceiling — *deprioritized*;
   only the 512-token case (70–75%) has headroom, worth folding into
   the sdpa/TTFT work rather than its own campaign.
6. **Streamed/offload path** (lean 20% MBU): Phase 5 territory —
   placement + SLC-aware expert caching (see 4× above), not a kernel
   campaign yet.

# Phase 2: closed

Gate met: op-level audit reproduces across rounds, cross-validates
against E2E within the same MBU band, cliffs localized, thermal
stability proven. Next build item: metal-cpp NA probe (quantized
input formats, fp8, `cooperative_tensor` reachability from
`mx.fast.metal_kernel`) — gates the prefill/sdpa campaign approach.
Then Phase 3 kickoff: MoE decode campaign (evaluator-interface spike:
OpenEvolve vs thin custom loop).
