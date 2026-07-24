# Repo guide for Claude Code sessions

This repo is a SOFTWARE ARTIFACT (see `README.md`): measurement
harness, verifier, census/audit suites, and the evolutionary kernel
pipeline. The OKF knowledge bundle (`index.md`, `log.md`,
`glossary.md`, `foundations/`, `subproblems/`, `model-serving/`,
`platforms/`, `project/`, and the root concept docs) lives in this
directory but is PRIVATE — gitignored, never committed. Keep
maintaining it locally exactly as before: new docs are OKF concepts
(YAML frontmatter with `type:`, listed in the directory's `index.md`,
logged in `log.md`); start at `index.md`; project design at
`project/design.md`. Anything meant for the public repo goes in
`README.md` or code-adjacent docs (e.g. `evolve/*/README.md`).

## Local LLM farm (offload coding tasks + collect baseline telemetry)

A local Qwen3-Coder-Next-80B (Q4, llama.cpp, streamed from SSD) is
available for farming out self-contained coding tasks:

```bash
tools/llm-farm/serve.sh fast &   # daily driver: Qwen3.6-35B-A3B in-RAM (~30-50 tok/s)
# serve.sh big = research artifact only (80B streamed): run solo for baseline
#   measurement, never casually - memory pressure froze this machine before
curl -s localhost:8090/health                     # check
python3 tools/llm-farm/farm.py --tag <label> "task prompt"    # or --file task.md
```

- Use it for: well-specified, small/medium codegen tasks that don't
  need repo context. Review its output before use.
- Every request auto-logs telemetry (TTFT, tok/s, cached/in/out tokens)
  to `telemetry/farm.jsonl` — do not disable; this is project baseline
  data. Tag requests meaningfully (`--tag`).
- Big model is slow (single-digit tok/s, minutes-long tasks are normal;
  it pages 49.6GB from SSD on a 24GB machine). For pipeline tests use
  `serve.sh smoke` instead.
