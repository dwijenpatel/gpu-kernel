# prefill: configurable chunk size up to 4096, with `--prefill-chunk auto`

## What

Raises the prefill chunk-size ceiling from 128 to 4096 tokens and adds a
`--prefill-chunk <n|auto>` CLI flag. `auto` picks the smallest allowed size
that covers the whole prompt, so typical prompts prefill in a single sweep
of the expert file. **Default is unchanged (128): no flag, no behavior
change.**

## Why

Prefill is I/O-bound, and the I/O is proportional to the number of chunks:
every chunk re-reads the routed experts for every layer. With C=128 a 3k-token
prompt makes ~24 passes over the expert file. Measured on an M5 (24 GB,
internal SSD), Qwen3.6-35B-A3B, chunk size vs. prefill:

| chunk | prefill I/O | prefill time |
|---|---|---|
| 128 (current) | 228 GB | 63.9 s |
| 512 | 80 GB | 30.9 s |
| 1024 | 45 GB | 24.0 s |
| 2048 | 31 GB | 20.3 s |
| 4096 | 18 GB | 17.6 s |

18 GB is the size of the install: one sweep, the floor for chunk-major
prefill. 4096 is where the curve flattens (and 4096 x topk/experts keeps
routed-expert grouping effective), hence the new cap.

## Evidence (this branch, via the CLI flag)

Protocol: warmup run, then measured run with `iostat` (disk0 totals) and
`/usr/bin/time -l` (peak RSS). Fixed seed 20260723, frozen
`real-generation-v1` prompts.

**Qwen3.6-35B-A3B, long-synthesis (2940-token prompt, 300 new):**

| arm | wall | prefill | prefill I/O | peak RSS | output |
|---|---|---|---|---|---|
| default (128) | 81.1 s | 63.3 s | 247 GB | 1132 MiB | — |
| `--prefill-chunk auto` | 37.6 s | 18.5 s | 38 GB | 1168 MiB | byte-identical |

**Gemma 4 26B-A4B, long-synthesis (3015-token prompt, 300 new)** — this is
the sliding-window path: Gemma has SWA layers, so the KV ring actually grows
with the chunk size:

| arm | wall | prefill I/O | peak RSS | output |
|---|---|---|---|---|
| default (128) | 70.8 s | 196 GB | 1592 MiB | — |
| `--prefill-chunk auto` | 43.5 s | 35 GB | 1591 MiB | byte-identical |

Peak RSS is flat on the SWA model because the ring is now sized from the
*configured* chunk, not the static cap: memory grows only when a larger
chunk is opted into. medium-review and short-explanation prompts:
token-identical under `auto` as well (short prompts resolve to a single
chunk either way).

## Changes

- `RuntimeConfiguration.allowedPrefillChunkTokens`: [32, 64, 128] -> [32...4096]
- `PrefillRuntimeConfig.maxChunkTokens`: 128 -> 4096 (doc comment records the measurement)
- `PrefillChunkScratch`: clamp follows `maxChunkTokens` instead of a hard 128
- `KVCacheManager`: SWA ring sized from the configured chunk (memory is opt-in)
- CLI: `--prefill-chunk <n|auto>`, validated against the allowed set; default 128
- Tests: widened parameterized coverage to all sizes, 4 new CLI tests, scratch
  scaling test; full suite green (520/520)

Happy to split the CLI flag from the ceiling raise if you'd prefer, or to
gate `auto` differently.
