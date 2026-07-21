#!/usr/bin/env bash
# One-shot memory sample -> CSV row. Run per-minute via launchd/cron.
# Row: iso_ts,free_pct,wired_gib,compressed_gib,swap_used_mb,llama_running
OUT="${1:-$HOME/repos/gpu-kernel/telemetry/memlog.csv}"
[[ -f "$OUT" ]] || echo "ts,free_pct,wired_gib,compressed_gib,swap_used_mb,llama_running" >> "$OUT"
ts=$(date +%Y-%m-%dT%H:%M:%S)
free=$(memory_pressure 2>/dev/null | awk -F': ' '/free percentage/{gsub(/%/,"",$2); print $2}')
read -r wired comp <<< "$(vm_stat | awk '/Pages wired/{w=$4} /occupied by compressor/{c=$5} END{gsub(/\./,"",w); gsub(/\./,"",c); printf "%.2f %.2f", w*16384/2**30, c*16384/2**30}')"
swap=$(sysctl -n vm.swapusage | awk '{gsub(/M/,"",$6); print $6}')
llama=$(pgrep -xq llama-server && echo 1 || echo 0)
echo "$ts,${free:-},$wired,$comp,$swap,$llama" >> "$OUT"
