# sdpa-decode campaign (#2)

Evolves `sdpa_decode(q, k, v, scale)` against `mx.fast.sdpa` — the one
op with verified double-digit headroom after the dependent-chain
re-audit (audit v2): 64% of the bandwidth roofline at qwen-GQA/32k KV
(the long-context regime where attention dominates decode), 49% at
gptoss's hd=64/many-heads shape.

Fitness = fitness-v2.1 pattern: 64-step dependent chains, rotating KV
buffers (SLC-defeating), paired alternating blocks vs the library
kernel, σ reported per eval, promotion only beyond max(2σ, 1%) with a
worst-of-3 spaced champion defense. Safety = same stack as moe_ffn
(static screen, subprocess isolation, dead-man switch, watchdog).
Bit-determinism is enforced by the verifier (no float atomics).

Seeds:
- `initial_program.py` — the library kernel (parity incumbent, 1.0).
- `seeds/splitk_a.py` — hand-written two-dispatch split-K
  flash-decode with GQA sharing. Measured honestly: **1.051× on
  gptoss_4k (beats the library)**, 0.24–0.30× on hd=256 shapes
  (diagnosed: register spill + serialized per-key simd_sums). Fed to
  the search as a scored exemplar with the diagnosis; a
  shape-dispatching hybrid is an explicitly suggested direction.

Launch (from repo root):

```bash
zsh evolve/sdpa_decode/launch_overnight.sh
```

(defaults: 250 iterations, $150 cap via CAMPAIGN_MAX_USD, watchdog
supervises with checkpoint-resume + one canary-gated hang restart).

Per-candidate telemetry: `telemetry/evolve.jsonl` (campaign
"sdpa_decode"); LLM cost/tokens: `telemetry/evolve_llm.jsonl`; traces:
`telemetry/evolve_trace_sdpa.jsonl`.
