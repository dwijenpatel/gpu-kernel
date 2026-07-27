#!/bin/zsh
# One-command overnight launch for the gdn_chunked campaign.
# Clears stray servers/runs, resets per-run state, STARTS the campaign,
# then starts a watchdog that supervises it (resume-on-crash,
# canary-gated restart on GPU hang). caffeinate keeps the machine awake
# on AC.
#
#   zsh evolve/gdn_chunked/launch_overnight.sh
#
# Overridable: CAMPAIGN_MAX_USD (default 150), CAMPAIGN_ITERATIONS (50).

set -u
cd "$(dirname "$0")/../.." || exit 1

pkill -f llama-server 2>/dev/null
pkill -f run_campaign.py 2>/dev/null
pkill -f watchdog.sh 2>/dev/null
rm -f telemetry/.gdn_chunked_best telemetry/.gdn_chunked_llm_spend \
      evolve/gdn_chunked/.gpu_lock
sleep 2

export CAMPAIGN_MAX_USD="${CAMPAIGN_MAX_USD:-150}"
export CAMPAIGN_ITERATIONS="${CAMPAIGN_ITERATIONS:-50}"

# 1) start the campaign now (log stream the watchdog also appends to)
nohup uv run python evolve/gdn_chunked/run_campaign.py \
      --iterations "$CAMPAIGN_ITERATIONS" \
      --seed "${CAMPAIGN_SEED:-evolve/gdn_chunked/initial_program.py}" \
      > /tmp/evolve_night_gdn.log 2>&1 &
camp_pid=$!
echo "campaign pid $camp_pid"

# 2) give it a head start, then launch the supervisor
sleep 5
nohup caffeinate -s zsh evolve/gdn_chunked/watchdog.sh \
      > /tmp/evolve_watchdog_prefill.out 2>&1 &
echo "watchdog pid $! (max_usd=$CAMPAIGN_MAX_USD iters=$CAMPAIGN_ITERATIONS)"
echo "check in ~3 min:  tail -5 /tmp/evolve_night_gdn.log"
