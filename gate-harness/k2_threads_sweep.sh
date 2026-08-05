#!/usr/bin/env bash
# k2_threads_sweep.sh — thread count, CCD placement and WASTE_XPAR on Kimi-K2 (1T).
#
# Why this is not a rerun of the Kimi-Linear sweep: LEARNED §47 records that the best
# setting INVERTS between models. On Kimi-Linear six threads beat eighteen and
# WASTE_XPAR=1 was worth 1.24x; on K3 six threads were 34% WORSE, because K3's applies
# are large enough to use the extra cores, and XPAR was a regression there since the
# batch that gives it parallelism is the same batch that barriers the read-ahead. K2 is
# a third model — 384 experts, top-8, moe_intermediate 2048, 60 MoE layers — and nobody
# has swept it. Carrying our Kimi-Linear setting over is exactly what §47 warns against.
#
# What makes this measurable at all: --temp 0 makes routing deterministic, so every arm
# reads the SAME experts in the same order. Observed across earlier runs: 8681 hit /
# 2839 miss identically. Only placement changes, so a tok/s difference cannot be a
# different amount of work. The script CHECKS that invariant and says so if it breaks.
#
# The finding that motivated it: at --budget 24G the run read 119.9 GB in 13.67 s, at
# 18G it read 151.4 GB in the same 13.67 s. A 26% swing in bytes moved wall time by 0%,
# so the 9100 PRO is not the limiter and the pace is set on the CPU side. That is where
# threads and placement live.
#
# TRUNK IS WIRED IN EVERY ARM (WASTE_MLOCK=trunk). Unwired, the trunk gets evicted and
# faulted back — measured 2.0x slower with 6.03 GB swapped in per run, which would swamp
# every effect this script is looking for. Wiring needs RLIMIT_MEMLOCK above the trunk
# size; the script REFUSES rather than producing quietly paged numbers.
#
# ROUND-MAJOR on purpose: this machine produces round-scoped low excursions (the
# maintainer's reading of our data — a low round is low across every configuration in
# it). Interleaving by round means such a round shifts all six arms together and the
# ranking still holds.
#
#   ./k2_threads_sweep.sh [-r reps] [-n tokens] [-b budget]
#
# SPDX-License-Identifier: Apache-2.0
set -uo pipefail
cd "$(dirname "$0")"

WASTE="${WASTE:-../waste/waste}"
CONTAINER="${CONTAINER:-/data/hermes/waste_containers/kimi-k2.waste}"
BUDGET="${BUDGET:-18G}"
NTOK="${NTOK:-24}"
REPS="${REPS:-3}"
COOLDOWN="${COOLDOWN:-10}"
PROMPT="${PROMPT:-Explain in one sentence why streaming experts from disk works.}"
while getopts "r:n:b:" o; do case $o in r) REPS=$OPTARG;; n) NTOK=$OPTARG;; b) BUDGET=$OPTARG;; esac; done

# label|threads|cpus|xpar        cpus empty = leave placement to the OS
# Zen 5 dual-CCD: CCD0 = 0-5,12-17   CCD1 = 6-11,18-23  (12-23 are the SMT siblings)
MATRIX=(
  "6t  1CCD phys   |6 |0-5      |0"   # the Kimi-Linear winner, carried over
  "12t 1CCD +SMT   |12|0-5,12-17|0"   # does SMT help, or thrash the LUT?
  "12t 2CCD phys   |12|0-11     |0"   # 2x cores, pays the Infinity Fabric hop
  "24t all         |24|         |0"   # everything, OS placement
  "6t  1CCD XPAR   |6 |0-5      |1"   # XPAR where it won on Kimi-Linear
  "12t 2CCD XPAR   |12|0-11     |1"   # XPAR with cores to feed it
)

TRUNK_GB=6                             # K2's trunk is 5.62 GB; round up for the guard
have_kb=$(ulimit -l)
if [ "$have_kb" != unlimited ] && [ "$have_kb" -lt $((TRUNK_GB * 1024 * 1024)) ]; then
    echo "SKIP: RLIMIT_MEMLOCK is ${have_kb} KB, under the ${TRUNK_GB} GB this needs."
    echo "      Wiring would fail per-buffer and every number here would be a paged"
    echo "      number — 2.0x slow and dominated by swap, not by placement."
    echo "      Raise it (systemd DefaultLimitMEMLOCK, or prlimit --pid on the parent)."
    exit 2
fi

OUT="results/k2_threads_sweep_$(date +%Y%m%d_%H%M%S).log"
mkdir -p results
exec > >(tee "$OUT") 2>&1

echo "# k2_threads_sweep  $(date -Is)"
echo "# $($WASTE version)"
echo "# container $CONTAINER"
echo "# budget=$BUDGET n=$NTOK reps=$REPS cooldown=${COOLDOWN}s WASTE_MLOCK=trunk"
echo "# memlock $(ulimit -l) KB   governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
echo "# mem: $(free -g | awk '/Mem:/{print $2" GiB total, "$7" GiB available"}')"
echo "# prompt: $PROMPT"
echo

# One run -> "tps hit miss". Parses the summary line, which is the only place `run`
# reports throughput (--json covers eval/tokenize/plan/info/bench, not run).
run_one() {  # threads cpus xpar
  local line
  sleep "$COOLDOWN"
  line=$(WASTE_MLOCK=trunk WASTE_XPAR="$3" \
         $WASTE run "$CONTAINER" "$PROMPT" -n "$NTOK" --temp 0 \
           --budget "$BUDGET" --threads "$1" ${2:+--cpus "$2"} 2>&1 \
         | grep -oE '\[[0-9]+ tokens.*\]' | tail -1)
  echo "$line" | awk '{
      for (i = 1; i <= NF; i++) {
          if ($i == "tok/s")  tps  = $(i-1)
          if ($i == "hit")    hit  = $(i-1)
          if ($i == "miss")   miss = $(i-1)
      }
      print (tps ? tps : "FAIL"), (hit ? hit : "?"), (miss ? miss : "?")
  }'
}

for rep in $(seq 0 "$REPS"); do
  if [ "$rep" = 0 ]; then echo "--- warm-up round (discarded) ---"
  else echo "--- round $rep --- nvme0n1 $(sensors 2>/dev/null | awk '/Composite/{print $2; exit}') ---"; fi
  for row in "${MATRIX[@]}"; do
    IFS='|' read -r name th cpus xp <<< "$row"
    name=$(echo "$name" | xargs); th=$(echo "$th" | xargs)
    cpus=$(echo "$cpus" | xargs); xp=$(echo "$xp" | xargs)
    read -r tps hit miss <<< "$(run_one "$th" "$cpus" "$xp")"
    tag=""; [ "$rep" = 0 ] && tag="  WARMUP"
    printf "%-17s t=%-3s xpar=%s cpus=%-10s : %7s tok/s  %s/%s%s\n" \
           "$name" "$th" "$xp" "${cpus:-<os>}" "$tps" "$hit" "$miss" "$tag"
  done
done

echo
echo "=== medians (warm-up excluded) ==="
med_of() { grep -F "$1" "$OUT" | grep -v WARMUP | grep -oE ': +[0-9.]+ tok/s' \
           | grep -oE '[0-9.]+' | sort -n \
           | awk '{a[NR]=$1} END{if(NR) printf "%.4f", (NR%2)? a[(NR+1)/2] : (a[NR/2]+a[NR/2+1])/2}'; }
BASE=""
for row in "${MATRIX[@]}"; do
  IFS='|' read -r name _ _ _ <<< "$row"; name=$(echo "$name" | xargs)
  m=$(med_of "$name"); [ -z "$BASE" ] && BASE="$m"
  printf "  %-17s %8s tok/s" "$name" "${m:-n/a}"
  [ -n "$m" ] && [ -n "$BASE" ] && awk -v m="$m" -v b="$BASE" \
      'BEGIN{ if (b>0) printf "   %+6.1f%% vs first arm", 100*(m/b-1) }'
  echo
done

echo
echo "=== invariant: identical expert work across every arm ==="
# The whole comparison rests on every arm REQUESTING the same experts. Compare
# hit+miss, NOT the hit/miss pair: the pair is not stable and expecting it to be was
# wrong. Routing is deterministic under --temp 0, but whether a given request HITS
# depends on what the LFRU still holds, which depends on thread interleaving. The first
# run of this script produced 7 distinct pairs (8681/2839 .. 8707/2813) — a 0.2% drift
# — while every single one summed to 11520 = 24 tokens x 8 experts x 60 MoE layers.
# Checking the pair called a valid ranking VOID over cache-timing noise.
grep -oE '[0-9]+/[0-9]+' "$OUT" | awk -F/ '{print $1+$2}' | sort -u \
  | awk '{print "  hit+miss = " $1} END{
      if (NR == 1) print "  OK — one total, so every arm requested the same experts"
      else print "  !! " NR " DIFFERENT totals — arms did different work, ranking is VOID" }'
echo
echo "Raw log: $OUT"
