#!/usr/bin/env bash
# xpar_placement.sh — does the cross-CCD placement penalty survive WASTE_XPAR=1?
#
# Why this exists: the placement numbers in the thread-placement issue were taken at
# engine defaults. `WASTE_XPAR=1` (src/model.c:214) changes the unit of parallelism
# from one task per row range to one task per routed expert, and docs/LEARNED.md §47
# measures it as the best VQ3R configuration on Kimi-Linear. A penalty that comes from
# splitting *row ranges* across two L3 domains might not survive a scheme that splits
# by expert instead — so the claim has to be re-measured under the strongest
# configuration, not only the default one.
#
# Design notes that the result depends on:
#   - ROUND-MAJOR. Every configuration is run once per round, so a round that is
#     systematically low (this machine produces occasional ~30% low outliers over long
#     campaigns) shifts all arms together and the within-round ratio still holds.
#   - Both XPAR arms run in the SAME session at whatever governor is set. The governor
#     does not move in-load clocks on amd_pstate active (powersave 5332 MHz vs
#     performance 5327), and a within-session ratio is what this needs anyway.
#   - bytes_read is printed for every run; if it differs across arms the comparison is
#     void, because the runs did different work.
#
#   ./xpar_placement.sh [-r reps] [-n tokens]
#
# SPDX-License-Identifier: Apache-2.0
set -uo pipefail
cd "$(dirname "$0")"

WASTE="${WASTE:-../waste/waste}"
CONTAINER="${CONTAINER:-$HOME/ai/waste_containers/kimi-linear-48b.waste}"
BUDGET="${BUDGET:-22G}"
NTOK="${NTOK:-512}"
REPS="${REPS:-3}"
THREADS="${THREADS:-6}"
COOLDOWN="${COOLDOWN:-15}"
while getopts "r:n:" o; do case $o in r) REPS=$OPTARG;; n) NTOK=$OPTARG;; esac; done

# label|cpuset  — the two that define the penalty, plus the all-CPUs case the issue
# also claims. Thread count is constant at 6 throughout; only placement varies.
MATRIX=(
  "1 CCD, 6 cpus       |0-5"
  "SPLIT 3+3 x2 CCDs   |0-2,6-8"
  "all 24 cpus         |0-23"
)

OUT="results/xpar_placement_$(date +%Y%m%d_%H%M%S).log"
mkdir -p results
exec > >(tee "$OUT") 2>&1

echo "# xpar_placement  $(date -Is)"
echo "# $($WASTE version)"
echo "# threads=$THREADS n=$NTOK budget=$BUDGET reps=$REPS cooldown=${COOLDOWN}s"
echo "# governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor), max $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq) kHz"
echo "# WASTE_XPAR: 0 = one task per row range (default), 1 = one task per routed expert"
echo

run_one() {  # cpus xpar -> "tps bytes"
  local json
  sleep "$COOLDOWN"
  json=$(WASTE_XPAR="$2" taskset -c "$1" "$WASTE" bench "$CONTAINER" \
           --budget "$BUDGET" -n "$NTOK" --threads "$THREADS" --json 2>&1 | grep -o '{.*}')
  echo "$(echo "$json" | grep -oE '"tok_per_s":[0-9.]+' | cut -d: -f2)" \
       "$(echo "$json" | grep -oE '"bytes_read":[0-9]+' | cut -d: -f2)"
}

for rep in $(seq 0 "$REPS"); do
  [ "$rep" = 0 ] && echo "--- warm-up round (discarded) ---" || echo "--- round $rep ---"
  for row in "${MATRIX[@]}"; do
    IFS='|' read -r name cpus <<< "$row"
    name=$(echo "$name" | xargs); cpus=$(echo "$cpus" | xargs)
    for xp in 0 1; do
      read -r tps br <<< "$(run_one "$cpus" "$xp")"
      tag=""; [ "$rep" = 0 ] && tag="  WARMUP"
      printf "%-22s XPAR=%s  cpus %-9s : %8s tok/s  bytes_read %s%s\n" \
             "$name" "$xp" "$cpus" "$tps" "$br" "$tag"
    done
  done
done

echo
echo "=== medians (warm-up excluded) ==="
printf "%-22s %12s %12s %10s\n" "config" "XPAR=0" "XPAR=1" "XPAR gain"
printf "%-22s %12s %12s %10s\n" "------" "------" "------" "---------"
med_of() {  # label xpar
  grep -F "$1" "$OUT" | grep -v WARMUP | grep -F "XPAR=$2" \
    | grep -oE ': +[0-9.]+ tok/s' | grep -oE '[0-9.]+' | sort -n \
    | awk '{a[NR]=$1} END{if(NR) printf "%.4f", (NR%2)? a[(NR+1)/2] : (a[NR/2]+a[NR/2+1])/2}'
}
declare -A M0 M1
for row in "${MATRIX[@]}"; do
  IFS='|' read -r name _ <<< "$row"; name=$(echo "$name" | xargs)
  M0[$name]=$(med_of "$name" 0); M1[$name]=$(med_of "$name" 1)
  awk -v n="$name" -v a="${M0[$name]}" -v b="${M1[$name]}" \
    'BEGIN{printf "%-22s %12s %12s %9.1f%%\n", n, a, b, (a>0)?100*(b/a-1):0}'
done

echo
echo "=== cross-CCD penalty, computed within each XPAR setting ==="
one="1 CCD, 6 cpus"; split="SPLIT 3+3 x2 CCDs"; all="all 24 cpus"
for xp in 0 1; do
  if [ "$xp" = 0 ]; then a=${M0[$one]}; b=${M0[$split]}; c=${M0[$all]}
  else a=${M1[$one]}; b=${M1[$split]}; c=${M1[$all]}; fi
  awk -v x="$xp" -v a="$a" -v b="$b" -v c="$c" 'BEGIN{
    printf "XPAR=%s: split 3+3 %+.1f%%   all-24 %+.1f%%   (vs one CCD)\n",
           x, 100*(b/a-1), 100*(c/a-1) }'
done
echo
echo "A penalty that shrinks toward 0% under XPAR=1 would mean it is a property of"
echo "row-range parallelism, not of the hardware. One that survives is a property of"
echo "the placement."
echo
awk '/bytes_read/{for(i=1;i<=NF;i++) if($i=="bytes_read") print $(i+1)}' "$OUT" \
  | sort -u | awk '{print "bytes_read: " $1} END{if(NR!=1) print "!! bytes_read DIFFERED — comparison void"}'
echo "Raw log: $OUT"
