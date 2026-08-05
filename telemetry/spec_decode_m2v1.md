# Speculative decoding M2' v1 — batched decode-forward verify (2026-08-05)

Machine: M5 base, 10-core GPU, 24 GB. Model: Qwen3.6-35B-A3B int4
(~/models/qwen36.gturbo). Runtime: slipstream (commit noted in git log,
"spec decode M2' v1"). Probe: /tmp/spec-code/code-task.json (repetitive
Python Config class, prompt-lookup's target domain), --max-new 512
--max-context 4096 --temperature 0 --seed 20260723, warm, no other
model process (pgrep guard clean).

## Arms (all --expert-cache-slots 128 unless noted)

| arm | tok/s | verify ms/round | replay ms total | notes |
| --- | --- | --- | --- | --- |
| baseline (no spec) | 27.71 | — | — | 512 tok / 18.48 s |
| M1 prefill-path verify (2026-08-05, prior session) | 14.3 | 206 | ~71/round | reference |
| M2' v1, 16 slots (default) | 11.01 | 275.7 | 9881 | union > slots: grouped fetch, extra syncs/layer |
| M2' v1, 128 slots, policy GEMV | 16.74 | 183.6 | 5069 | single-group fast path |
| M2' v1, 128 slots, forceQMM | 16.70 | 180.5 | 5484 | QMM ~= repeatedGEMV at t=9: NO amortization |
| M2' v1, 128 slots, + batched head (QMM+argmax) | 16.88 | 178.6 | 5450 | head gpu 20.1 -> 18.3 ms/round (floor ~4.5) |

Determinism gate: PASSES on every arm (byte-identical stdout across
repeat runs). Acceptance identical to M1 on all M2' arms: 111 rounds,
drafted 840, accepted 33.9%, emitted/round 3.57 — the batched forward
is token-exact vs the M1 verify on this workload.

## Attribution (final arm; new spec-fwd counters, verify+replay combined)

- cb1 GPU 14369 ms over 8560 layer-waits = 1.68 ms/layer-pass avg
  (~3 ms/layer at t=9): DOMINATES.
- wake (wait wall minus GPU) ~0.53 ms/wait; union-fetch io await
  0.42 ms/layer-pass; together ~37 ms/round — the per-round fixed
  cost, which IS successfully amortized across the batch.
- head gpu 18.3 ms/round batched via prefill QMM (weights-once floor
  ~4.5 ms: the QMM runs at ~1/8 the fused head's efficiency here).
- union size: 31.3 experts/layer at t~9 vs 69 per-token slots
  (55% overlap on code) — gather-GEMM over the union halves expert
  traffic vs the per-token loop.

## Findings (full detail: slipstream docs/SPEC_DECODE.md; technique:
METHODOLOGY.md revision 2026-08-05)

1. Existing "batched" QMM kernels cost ~t GEMVs at t<=9; their own
   t>=32 dispatch crossover encoded this. The 47 ms/round target was
   priced on a kernel capability that does not exist yet.
2. MoE expert reads scale with VERIFIED tokens, not emitted tokens:
   2.5x expert bytes per emitted token at 33.9% acceptance, t=9.
3. Measured floor with the two missing kernels built (multi-row
   weights-once int4 GEMV for projections+head; union gather-GEMM
   routed FFN): ~72 ms/round => ~20 ms/emitted => ~1.8x sequential on
   code at today's acceptance. M2' v2 is a kernel campaign.

Raw run logs: /tmp/spec-code/m2/ (session-local; summary here is the
durable record).
