# Project — Near-Roofline Kernels for Apple Silicon

The active project this bundle's knowledge feeds: building near-roofline
LLM inference kernels for M5/M4, with an evolutionary-search core.

* [Project design](design.md) - Ratified design: strategy, hardware plan, architecture, phases with gates, risks, and success criteria.
* [Performance model](performance-model.md) - Pre-census happy-path speedup estimates for streamed 80B-A3B on base M5; assumptions explicit and falsifiable.
* [Baseline farm](baseline-farm.md) - Local Qwen3-Coder-Next serving rig with per-request telemetry; Phase-0 deliverable.
* [Phase 0 gate report](phase0-report.md) - Exit-gate evidence: overnight reproducibility PASS + verifier cheat-catching PASS (2026-07-21).
* [M5 census](m5-census.md) - Measured rooflines (2026-07-22): NA confirmed real (15.4 TFLOPS fp16, 3.6x ALU), 120GB/s peak, 7GB/s gather floor, ridge 128 FLOP/byte.
* [Phase 2 audit](audit-report.md) - Ranked opportunity map (2026-07-23, corrected same day): MoE decode 38-45% MBU at full-FFN granularity (first campaign, target 1.3-1.8x); the "gather_qmm slower than loop" finding was a launch-overhead artifact and is withdrawn; prefill near NA ceiling; no thermal throttle.
* [NA probe](na-probe-report.md) - Harness v2 (2026-07-23): Metal-4 tensor ops reachable from mx.fast.metal_kernel (bit-exact, cooperative epilogues work); int8 18.6 TFLOPS > fp16 ceiling; packed int4 native; fp8 ruled out.
