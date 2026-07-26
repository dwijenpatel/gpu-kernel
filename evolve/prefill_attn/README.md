# Campaign #3: prefill attention at hd=256 on the Neural Accelerators

MLX ships no fused prefill attention kernel at hd=256; the fallback is
two NA matmuls plus a softmax at 34-44% of the fp16 ceiling. The seed
(`initial_program.py`) is a hand-written NA-path flash kernel that beats
that fallback **1.3x on causal prefill** — per METHODOLOGY section 5, a
search is only started once a hand-written kernel already wins.

What the search tunes: BQ/BK/PARTS/TG, simdgroup count, softmax
parallelization, tile-loop structure, dispatch shape. Remaining known
target: unmasked mode sits at 0.87-1.08x (production prefill is always
causal, so unmasked is reported but unscored).

## Differences from campaign #2 (sdpa_decode)

- **Barriers allowed.** The NA flash structure requires
  threadgroup-memory staging between matmul2d ops. The static screen
  drops the barrier ban; protection is the 240s subprocess SIGKILL, the
  dead-man switch, prompt-level uniformity rules, and ATTENDED launch.
- **Reference outputs disk-cached** (`.ref_cache/`, gitignored): the
  fp32 reference materialises a 4 GiB score tensor at the main shape;
  computing it per candidate would dominate eval cost. Delete the
  directory to force a rebuild.
- **Causal-only scoring.** combined_score = geomean causal speedup over
  three search shapes; both modes plus four ragged holdouts (incl.
  hd=192) must be CORRECT.

## Running

```bash
# smoke (3 iterations, ~$1):
CAMPAIGN_MAX_USD=3 uv run python evolve/prefill_attn/run_campaign.py --iterations 3

# full overnight campaign — LAUNCH ATTENDED (barrier deadlock risk):
zsh evolve/prefill_attn/launch_overnight.sh
```

Eval cost ~65s/candidate (measured). Budget: `CAMPAIGN_MAX_USD`
(default 150), `CAMPAIGN_ITERATIONS` (default 250). Telemetry:
`telemetry/evolve.jsonl` (per candidate), `evolve_llm.jsonl` (per LLM
call + spend), `evolve_trace_prefill_attn.jsonl` (full trace),
`evolve_watchdog.jsonl` (supervisor decisions).
