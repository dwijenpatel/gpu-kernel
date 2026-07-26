#!/bin/zsh
# Overnight watchdog for the prefill_attn campaign.
#
# Checks every 30 min for up to ~9.5h:
# - run alive, or finished normally      -> keep sleeping / exit
# - crashed (no dead-man file)           -> relaunch from latest
#                                           checkpoint (max 2 times)
# - dead-man switch engaged (GPU hang)   -> wait 10 min, run a canary
#   GPU probe in a killable subprocess; if and ONLY if it passes,
#   archive the kill-file and relaunch from the latest checkpoint —
#   once per night. A second dead-man trigger, or a failed/hung
#   canary, ends the night (machine state is suspect; no more GPU).
#
# All decisions are appended to telemetry/evolve_watchdog.jsonl.

set -u
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
DIR="$REPO/evolve/prefill_attn"
OUT="$DIR/openevolve_output"
KILL="$OUT/GPU_HANG_STOP"
LOG="/tmp/evolve_night_prefill.log"
WLOG="$REPO/telemetry/evolve_watchdog.jsonl"
ITER="${CAMPAIGN_ITERATIONS:-250}"
export CAMPAIGN_MAX_USD="${CAMPAIGN_MAX_USD:-150}"

hang_restarts=0
crash_restarts=0

note() {
  echo "{\"ts\":\"$(date +%Y-%m-%dT%H:%M:%S)\",\"event\":\"$1\",\"detail\":\"$2\"}" >> "$WLOG"
  echo "$(date +%H:%M:%S) watchdog: $1 $2"
}

latest_ckpt() {
  setopt local_options null_glob   # unmatched glob -> empty, not a zsh error
  local cks=("$OUT"/checkpoints/checkpoint_*)
  (( ${#cks} )) && printf '%s\n' "${cks[@]}" | sort -t_ -k2 -n | tail -1
}

relaunch() {
  local ck; ck="$(latest_ckpt)"
  local args=(--iterations "$ITER")
  [[ -n "$ck" ]] && args+=(--checkpoint "$ck")
  (cd "$REPO" && nohup uv run python evolve/prefill_attn/run_campaign.py "${args[@]}" >> "$LOG" 2>&1 &)
  note "relaunch" "checkpoint=${ck:-none}"
}

canary_ok() {
  (cd "$REPO" && timeout 45 uv run python -c "
import mlx.core as mx
a = mx.random.normal((1024, 1024)).astype(mx.float16)
mx.eval(a @ a)
print('canary ok')" >/dev/null 2>&1)
}

note "start" "iter=$ITER max_usd=$CAMPAIGN_MAX_USD"
for i in $(seq 1 19); do
  sleep 1800
  if pgrep -f run_campaign.py >/dev/null; then
    continue
  fi
  if grep -q "Evolution complete" "$LOG" 2>/dev/null && [[ ! -f "$KILL" ]]; then
    note "finished" "normal completion"
    exit 0
  fi
  if [[ -f "$KILL" ]]; then
    if (( hang_restarts >= 1 )); then
      note "halt" "second dead-man trigger; leaving GPU alone until morning"
      exit 1
    fi
    note "dead-man" "cooling down 10 min before canary"
    sleep 600
    if canary_ok; then
      hang_restarts=$((hang_restarts + 1))
      mv "$KILL" "$OUT/GPU_HANG_STOP.$(date +%H%M%S).handled"
      note "canary-pass" "restarting after hang #$hang_restarts"
      relaunch
    else
      note "halt" "canary failed or hung; machine suspect — stopping for the night"
      exit 1
    fi
  else
    if (( crash_restarts >= 2 )); then
      note "halt" "third crash; stopping"
      exit 1
    fi
    crash_restarts=$((crash_restarts + 1))
    note "crash" "restart #$crash_restarts"
    relaunch
  fi
done
note "end" "watchdog window elapsed"
