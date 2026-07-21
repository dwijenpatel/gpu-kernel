#!/usr/bin/env bash
# Live memory/pressure monitor for model-serving tests.
# Usage: tools/llm-farm/memwatch.sh [interval_seconds]   (Ctrl-C to stop)
INTERVAL="${1:-5}"
while true; do
  ts=$(date +%H:%M:%S)
  pressure=$(memory_pressure 2>/dev/null | awk -F': ' '/System-wide memory free percentage/{print $2}')
  swap=$(sysctl -n vm.swapusage | awk '{print $6}')
  phys=$(top -l 1 -s 0 2>/dev/null | awk '/PhysMem/{print $2" used ("$4" wired), "$8" unused"}')
  srv=$(pgrep -x llama-server >/dev/null && footprint -p "$(pgrep -x llama-server | head -1)" 2>/dev/null | awk '/phys_footprint:/{print "server="$2; exit}')
  echo "$ts  free=${pressure:-?}  swap=$swap  $phys  ${srv:-server=down}"
  sleep "$INTERVAL"
done
