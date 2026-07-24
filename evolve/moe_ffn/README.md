# MoE expert-FFN campaign

Evolves `prepare()`/`moe_ffn()` (see [initial_program.py](initial_program.py)
for the contract) against the mlx-lm-style triple-`gather_qmm` baseline,
orchestrated by OpenEvolve with this repo's measurement discipline
wrapped in [evaluator.py](evaluator.py).

Mutations come from **Sonnet 5 via a hardened `claude -p` adapter**
([claude_mutator.py](claude_mutator.py): settings/MCP/slash isolation,
`--max-turns 1` pure completion, JSON-envelope cost telemetry to
`telemetry/evolve_llm.jsonl`, process-group kill on timeout,
exponential backoff + rate-limit-wall cooldown, run-level spend cap
via `CAMPAIGN_MAX_USD`). Local-model mutation was measured
impractical (35B thinking at 19 tok/s: 0 iterations in 30 min) and
local "diversity" was dropped deliberately (correlated-blind-spot
findings). No farm server is needed for the campaign.

Launch via the library-API launcher (the CLI path cannot inject the
adapter). Initial program = the fused Design-B seed
(`seeds/fused_b.py`); the evaluator's baseline stays MLX gather_qmm:

```bash
CAMPAIGN_MAX_USD=150 nohup uv run python evolve/moe_ffn/run_campaign.py \
  --iterations 200 > /tmp/evolve_night.log 2>&1 &
```

Resume: add `--checkpoint evolve/moe_ffn/openevolve_output/checkpoints/checkpoint_<N>`.
Reset per-run state before a fresh campaign: `rm -f telemetry/.moe_ffn_best telemetry/.moe_ffn_llm_spend`.

## Spike results (2026-07-23, 10 iterations, farm day-20b as mutator)

Pipeline acceptance PASSED:
- seed scored ≈1.0 vs itself through the full cascade (paired,
  order-alternating A/B — ratio stayed clean even with llama-server
  competing for the GPU);
- broken candidates died in stage1/verify with errors returned via
  artifacts; parse failures handled; checkpoint→resume worked;
- "best" (1.044×) was flagged by the >noise-band scrutiny rule,
  re-evaluated 3× fresh → 0.96/0.99/0.99 — semantically identical to
  the seed; winner's curse demonstrated and caught.

Contract/wiring lessons encoded here:
- cascade functions must be named `evaluate_stage1`/`evaluate_stage2`
  (a bare `evaluate` silently runs stage1 only);
- every return path must include every custom feature-dimension
  metric (`mbu_pct`) or `database.add` raises and the candidate + its
  artifacts are lost;
- avoid model names matching openevolve's reasoning-model prefixes
  (`gpt-oss-*` etc.) with local servers — that branch drops
  `temperature`;
- eval noise floor is ±4%: campaign runs need champion re-verification
  (fresh decisive paired run before crowning a new best).

Every evaluation logs a JSONL row to `telemetry/evolve.jsonl`
(publication raw data — includes failures); evolution traces go to
`telemetry/evolve_trace_moe_ffn.jsonl`.

## Known dead ends at product shapes (do not re-try as MLX-op recombos)

Measured 2026-07-23: per-expert loop over pre-sliced weights 0.77×;
per-expert gather dispatches 0.53×; gate‖up concat fusion ≈1.0×.
Baseline = 38–45% MBU. The headroom (→60–70%+) most likely needs a
fused custom Metal kernel (one pass over each expert's three weight
matrices) — that is what the real campaign, with a stronger mutation
model and larger budget, is for.
