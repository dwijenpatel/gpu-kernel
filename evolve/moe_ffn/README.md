# MoE expert-FFN campaign

Evolves `prepare()`/`moe_ffn()` (see [initial_program.py](initial_program.py)
for the contract) against the mlx-lm-style triple-`gather_qmm` baseline,
orchestrated by OpenEvolve with this repo's measurement discipline
wrapped in [evaluator.py](evaluator.py).

Launch (from repo root; farm serving on :8090 for the local-LLM config):

```bash
OPENAI_API_KEY=dummy uv run python -m openevolve.cli \
  evolve/moe_ffn/initial_program.py evolve/moe_ffn/evaluator.py \
  --config evolve/moe_ffn/config.yaml --iterations 10 \
  --output evolve/moe_ffn/openevolve_output
```

Resume: add `--checkpoint evolve/moe_ffn/openevolve_output/checkpoints/checkpoint_<N>`.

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
