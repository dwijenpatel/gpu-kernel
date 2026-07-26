"""Hardened Sonnet-5 mutation engine for the campaign.

Subclasses openevolve's ClaudeCodeLLM (claude -p headless), adding the
patterns proven in ~/repos/outrigger and ~/repos/one-punch:

- settings/tool isolation: --setting-sources "" (no user/project
  settings or hooks leak into the worker), --strict-mcp-config (zero
  MCP servers), --disable-slash-commands, --max-turns 1 (pure
  completion: the mutator answers once, no tool loop).
- --output-format json: the envelope's .result is the response; usage
  and total_cost_usd go to telemetry/evolve_llm.jsonl per call
  (publication raw data + spend audit). Fail-safe parse: scan stdout
  in reverse for the last {-line if the strict parse fails.
- process-group kill: start_new_session + killpg(SIGKILL) on timeout,
  so a wedged CLI (and any children) dies as a group.
- retry with exponential backoff; usage/rate-limit wall detection
  (outrigger's looks_like_wall) gets one long cooldown before the
  final attempt instead of burning fast retries.
- run-level spend cap: cumulative cost > MAX_RUN_USD raises on every
  subsequent call, which zero-scores iterations until early stopping
  ends the run.
- env: CLAUDE_CODE_DISABLE_AUTO_MEMORY=1 (fresh session means fresh).
"""

import asyncio
import json
import os
import signal
import subprocess
import time

from openevolve.llm.claude_code import ClaudeCodeLLM

_DIR = os.path.dirname(os.path.abspath(__file__))
TELEMETRY = os.path.join(os.path.dirname(os.path.dirname(_DIR)),
                         "telemetry", "evolve_llm.jsonl")
SPEND_FILE = os.path.join(os.path.dirname(os.path.dirname(_DIR)),
                          "telemetry", ".prefill_attn_llm_spend")
MAX_RUN_USD = float(os.environ.get("CAMPAIGN_MAX_USD", "150.0"))

WALL_MARKERS = ("usage limit", "rate limit", "limit reached",
                "out of extra usage", "overloaded")


def _spent():
    try:
        return float(open(SPEND_FILE).read().strip())
    except Exception:
        return 0.0


def _add_spend(usd):
    # read-modify-write under flock: 4 parallel workers race otherwise
    # (measured: spend file said $0.64 while true telemetry spend was
    # $14.10 — the cap must see true cumulative spend)
    import fcntl
    with open(SPEND_FILE + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            cur = _spent()
            with open(SPEND_FILE, "w") as f:
                f.write(f"{cur + usd:.6f}")
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


class HardenedClaudeLLM(ClaudeCodeLLM):
    def __init__(self, model_cfg=None):
        super().__init__(model_cfg)
        # YAML configs carry explicit None for unset fields, which the
        # parent's getattr defaults do not catch
        if not self.max_budget_usd:
            # YAML llm.max_budget_usd does NOT flow through openevolve's
            # model config (verified 2026-07-26: a $12 config value ran as
            # $5). This fallback IS the effective cap; measured Opus xhigh
            # calls cost $2.3-2.4, so $25 is headroom, not a rail.
            self.max_budget_usd = 25.0
        self.effort = getattr(model_cfg, "reasoning_effort", None) or "xhigh"
        self.timeout = self.timeout or 240
        self.retries = self.retries if self.retries is not None else 3
        self.retry_delay = self.retry_delay or 5

    async def generate_with_context(self, system_message, messages, **kwargs):
        if _spent() >= MAX_RUN_USD:
            raise RuntimeError(
                f"campaign spend cap hit (${_spent():.2f} >= ${MAX_RUN_USD})")
        user_content = "\n\n".join(
            m.get("content", "") for m in messages if m.get("role") == "user")
        cmd = ["claude", "-p", "--model", self.model,
               "--no-session-persistence", "--output-format", "json",
               "--setting-sources", "", "--strict-mcp-config",
               "--disable-slash-commands", "--max-turns", "8",
               "--max-budget-usd", str(self.max_budget_usd),
               "--effort", self.effort]
        if system_message:
            cmd += ["--system-prompt", system_message]
        cmd.append(user_content)

        loop = asyncio.get_event_loop()
        last_err = None
        for attempt in range(self.retries + 1):
            try:
                return await loop.run_in_executor(
                    None, lambda: self._call(cmd))
            except Exception as e:  # noqa: BLE001
                last_err = e
                if attempt >= self.retries:
                    raise
                wall = any(m in str(e).lower() for m in WALL_MARKERS)
                delay = 300 if wall else self.retry_delay * (2 ** attempt)
                await asyncio.sleep(delay)
        raise last_err

    def _call(self, cmd):
        env = dict(os.environ, CLAUDE_CODE_DISABLE_AUTO_MEMORY="1")
        t0 = time.perf_counter()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True,
                                stdin=subprocess.DEVNULL, env=env,
                                start_new_session=True)
        try:
            stdout, stderr = proc.communicate(timeout=self.timeout)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            proc.wait()
            raise RuntimeError(f"claude CLI timed out ({self.timeout}s)")
        if proc.returncode != 0:
            raise RuntimeError(
                f"claude CLI exit {proc.returncode}: "
                f"stderr={stderr.strip()[-300:]!r} "
                f"stdout={stdout.strip()[-500:]!r}")
        obj = None
        try:
            obj = json.loads(stdout.strip())
        except json.JSONDecodeError:
            for line in reversed(stdout.splitlines()):
                if line.lstrip().startswith("{"):
                    try:
                        obj = json.loads(line)
                        break
                    except json.JSONDecodeError:
                        continue
        if obj is None:
            raise RuntimeError(f"unparseable CLI output: {stdout[:300]}")
        # max_turns with usable text is a soft failure: the model
        # answered but also attempted a (denied) tool. Accept the text.
        reason = obj.get("terminal_reason") or ""
        text = obj.get("result")
        if obj.get("is_error") and not (
                isinstance(text, str) and "```" in text):
            raise RuntimeError(
                f"CLI error (reason={reason}): {str(obj)[:300]}")
        cost = obj.get("total_cost_usd") or 0.0
        _add_spend(cost)
        try:
            u = obj.get("usage") or {}
            with open(TELEMETRY, "a") as f:
                f.write(json.dumps(dict(
                    ts=time.strftime("%Y-%m-%dT%H:%M:%S"),
                    campaign="prefill_attn", model=self.model,
                    cost_usd=cost, spend_total=_spent(),
                    wall_s=round(time.perf_counter() - t0, 1),
                    in_tokens=u.get("input_tokens"),
                    out_tokens=u.get("output_tokens"),
                    cache_read=u.get("cache_read_input_tokens"),
                    cache_write=u.get("cache_creation_input_tokens"))) + "\n")
        except Exception:  # noqa: BLE001 — telemetry never blocks
            pass
        if not isinstance(text, str) or "```" not in text:
            raise RuntimeError(
                f"no code block in result (reason={reason}): "
                f"{str(text)[:200]}")
        return text


def init_client(model_cfg):
    return HardenedClaudeLLM(model_cfg)
