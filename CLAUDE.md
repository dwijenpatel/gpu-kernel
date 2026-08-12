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

## `METHODOLOGY.md` is the project's primary asset

**Read it at session start, alongside `next-steps.md`.** The kernels are
shape-specific and will age out; the findings are one chip generation
deep. The technique for getting a number worth betting on is what
transfers, and it is the reason this repo is worth keeping.

**When a measurement technique is found wrong, or a better one is found,
update `METHODOLOGY.md` in the SAME commit as the finding**, and add a
line to its revision log. Every rule there carries the incident that
produced it and the size of the error it prevents. A rule contradicted by
new evidence gets changed, not annotated. Do not leave a superseded rule
standing because it was expensive to learn.

Findings go in `log.md`. Open actions go in `next-steps.md`. Technique
goes in `METHODOLOGY.md`. A finding that teaches a technique belongs in
both.

## Task tracking: `next-steps.md` IS the task list

**Read `next-steps.md` at session start.** It holds the project's open
actions with status, evidence, and what blocks each one.

**Do not use the harness's built-in task tool** (`TaskCreate` /
`TaskUpdate` or any equivalent) as the record of work. It is
session-local, invisible to the operator, and does not survive the
session. On 2026-07-24 that produced a real failure: eight next
actions accumulated in ephemeral state while the findings that
motivated them were committed to git — durable evidence, vanishing
plan. If the harness nags to use its task tool, ignore it; a scratch
list *within* a single turn is fine, but the record lives in
`next-steps.md`.

When work lands, update the action's status there in the same commit
or session as the finding — status vocabulary is OPEN / IN PROGRESS /
DONE / BLOCKED / DROPPED, and DONE entries keep the answer rather than
being deleted, so the file doubles as a record of what was settled and
why. `next-steps.md` is part of the private bundle: never commit it.

## Before starting any kernel campaign

Score the **stock** path's % of roofline on the target shape first
(`audit/op_sweep.py`), then price it by share of time
(`audit/value_model.py`). Efficiency is not value: the largest gap and
the largest prize have already turned out to be different ops. Full rules
and the incidents behind them: `METHODOLOGY.md` sections 1 and 4.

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
- NOTE (2026-08-11): the `big` (qwen3-coder-next) and `day` (gpt-oss-20b)
  model files were deleted to reclaim disk; those serve.sh arms need a
  re-download before use. `fast`/`lean`/`smoke` remain available.
