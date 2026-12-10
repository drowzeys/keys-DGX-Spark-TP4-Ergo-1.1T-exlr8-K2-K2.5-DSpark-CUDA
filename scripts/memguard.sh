#!/usr/bin/env bash
# memguard.sh [LIMIT_GIB] [SECONDS]: run on the controller BEFORE scripts/serve.sh start or bench_gen.sh. Takes each
# Spark's MemAvailable as its baseline, then every second; if any node's drop passes LIMIT_GIB (default 104.8, under
# the 105 GiB a GB10 can give a rank and stay healthy), it ends the tf-ergo-cuda processes on all four Sparks: the run
# fails, not the node. Peak drops a node go to memguard.peaks in this folder (MEMGUARD_PEAKS overrides).
# The engine's own guard (ERGO_MEM_FLOOR_GIB=8) ends a rank when its node falls under 8 GiB free; this one also
# covers the page cache and other programs. It never fired in the K2 and K2.5 runs reported here (it did end a K3 run).
set -uo pipefail
. "$(dirname "$0")/common.sh"
L=${1:-104.8}; T=${2:-86400}; P=${MEMGUARD_PEAKS:-$HERE/memguard.peaks}
avail() { on "$1" 'awk "/MemAvailable/{print \$2}" /proc/meminfo'; }
declare -A B; declare -A M
for h in "${HOSTS[@]}"; do B[$h]=$(avail "$h"); M[$h]=0; done
echo "baseline kB: ${B[*]}  limit $L GiB"
end=$(( $(date +%s) + T ))
while [ "$(date +%s)" -lt "$end" ]; do
  for h in "${HOSTS[@]}"; do
    a=$(avail "$h") || continue
    d=$(( B[$h] - a )); [ "$d" -gt "${M[$h]}" ] && M[$h]=$d
    if awk -v d="$d" -v l="$L" 'BEGIN{exit !(d/1048576 > l)}'; then
      echo "$(date +%T) KILL: $h drop $(awk -v d="$d" 'BEGIN{printf "%.2f", d/1048576}') GiB > $L"
      for k in "${HOSTS[@]}"; do on "$k" "pkill -f '[t]f-ergo-cuda-'"; done; exit 1
    fi
  done
  for h in "${HOSTS[@]}"; do printf "%s %.2f\n" "$h" "$(awk -v d="${M[$h]}" 'BEGIN{print d/1048576}')"; done > "$P"
  sleep 1
done
