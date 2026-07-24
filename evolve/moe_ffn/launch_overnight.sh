#!/bin/zsh
# One-command overnight launch for the moe_ffn campaign.
# Clears stray servers/runs, resets per-run state, then starts the
# watchdog (which launches and supervises the campaign) under
# caffeinate so the machine stays awake on AC.
#
#   zsh evolve/moe_ffn/launch_overnight.sh
#
# Overridable: CAMPAIGN_MAX_USD (default 150), CAMPAIGN_ITERATIONS (250).

set -u
cd "$(dirname "$0")/../.." || exit 1

pkill -f llama-server 2>/dev/null
pkill -f run_campaign.py 2>/dev/null
rm -f telemetry/.moe_ffn_best telemetry/.moe_ffn_llm_spend \
      evolve/moe_ffn/.gpu_lock
sleep 2

export CAMPAIGN_MAX_USD="${CAMPAIGN_MAX_USD:-150}"
export CAMPAIGN_ITERATIONS="${CAMPAIGN_ITERATIONS:-250}"

nohup caffeinate -s zsh evolve/moe_ffn/watchdog.sh \
      > /tmp/evolve_watchdog.out 2>&1 &
echo "launched watchdog pid $! (max_usd=$CAMPAIGN_MAX_USD iters=$CAMPAIGN_ITERATIONS)"
echo "check in ~2 min:  tail -3 /tmp/evolve_night.log"
