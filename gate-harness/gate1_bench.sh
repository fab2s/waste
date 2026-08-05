#!/usr/bin/env bash
# gate1_bench.sh — WASTE decode throughput under controlled thread placement.
#
# Why placement and not just thread count: on a multi-CCD Ryzen (9900X = 6+6,
# separate 32 MB L3 per CCD) the scheduler's choice of *where* threads land
# varies more between runs than the thread *count* does. An unpinned scan
# therefore measures the scheduler, not the engine. Every run here is pinned.
#
# Design decisions that matter, learned by getting them wrong first:
#   * COOLDOWN between runs, so thermal state is comparable. Without it the
#     scan drifts monotonically downward and looks like a thread-count effect.
#   * FIXED -n across the whole matrix. --threads is NOT independent of -n:
#     it also sizes the reader/prefetch pool, so at low token counts the cold
#     ramp dominates and the ranking inverts. Never compare across -n.
#   * -n 1024 by default: misses are unique-expert FIRST TOUCHES (a fixed
#     cost), so hit rate rises with length — 94% @256, 96.5% @512, 98.1% @1024.
#     At 98.1% the disk is ~5% of the time, which is as close to a pure CPU
#     measurement as this engine gets.
#   * NEVER pin to exactly --threads CPUs. The compute pool and the reader
#     pool then fight over the same cores and variance explodes (±40%).
#     Give at least 2x the CPUs.
#   * bytes_read is printed for every run. If it is not identical across the
#     matrix, the runs did different work and the comparison is void.
#
#   ./gate1_bench.sh [-n TOKENS] [-r REPEATS]
#
# SPDX-License-Identifier: Apache-2.0
set -uo pipefail
cd "$(dirname "$0")"

NTOK=1024
REPS=2
while [ $# -gt 0 ]; do
  case "$1" in
    -n) NTOK="$2"; shift 2 ;;
    -r) REPS="$2"; shift 2 ;;
    *)  echo "usage: $0 [-n TOKENS] [-r REPEATS]" >&2; exit 2 ;;
  esac
done

WASTE="${WASTE:-../waste/waste}"
CONTAINER="${CONTAINER:-$HOME/ai/waste_containers/kimi-linear-48b.waste}"
BUDGET="${BUDGET:-22G}"
COOLDOWN="${COOLDOWN:-15}"
OUT="${OUT:-results/bench_$(date +%Y%m%d_%H%M%S).log}"
mkdir -p "$(dirname "$OUT")"

[ -x "$WASTE" ] || { echo "no WASTE binary at $WASTE" >&2; exit 1; }
[ -d "$CONTAINER" ] || { echo "no container at $CONTAINER" >&2; exit 1; }

gov=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)
[ "$gov" = "performance" ] || cat >&2 <<EOF
WARNING: governor is '$gov', not 'performance'.
         It resets on every reboot. Fix with:
           sudo cpupower frequency-set -g performance
         Continuing anyway — the value is recorded in the log.
EOF

ccd_temp() { awk '{printf "%.0f", $1/1000}' /sys/class/hwmon/hwmon*/temp2_input 2>/dev/null | head -c3; }
busy_clk() { # average clock of the pinned CPUs only, sampled mid-run
  local cpus="$1"
  taskset -c "$cpus" grep MHz /proc/cpuinfo 2>/dev/null | awk '{s+=$4;n++} END{if(n)printf "%.0f",s/n}'
}

# name | cpuset | compute threads
# CCD1 = physical 0-5  (SMT siblings 12-17)
# CCD2 = physical 6-11 (SMT siblings 18-23)
#
# Ordered so the comparisons that matter are adjacent:
#
#   rows 1-3 isolate PLACEMENT at constant thread count AND constant CPU count.
#     6 threads on 6 CPUs, all within one CCD, versus the same 6 threads on 6
#     CPUs split 3+3 across both CCDs. Identical work, identical parallelism,
#     only locality differs — this is the cross-CCD measurement. Row 3 repeats
#     row 1 on the other CCD as a symmetry check; the two should agree, and if
#     they do not, something is asymmetric about the machine, not the engine.
#
#   rows 4-5 isolate AVAILABLE CPUS at constant thread count. Same 6 compute
#     threads given 12 or 24 CPUs to roam: tests whether letting the scheduler
#     migrate them helps or hurts.
#
#   rows 6-8 vary thread count with placement held as favourable as possible.
MATRIX=(
  "6thr  1 CCD, 6 cpus      |0-5         |6"
  "6thr  SPLIT 3+3 x2 CCDs  |0-2,6-8     |6"
  "6thr  other CCD, 6 cpus  |6-11        |6"
  "6thr  1 CCD + SMT (12cpu)|0-5,12-17   |6"
  "6thr  all 24 cpus        |0-23        |6"
  "12thr 1 CCD + SMT        |0-5,12-17   |12"
  "12thr both CCDs phys     |0-11        |12"
  "24thr all 24 cpus        |0-23        |24"
)

{
  echo "# gate1_bench $(date -Is)"
  echo "# container=$CONTAINER budget=$BUDGET n=$NTOK reps=$REPS governor=$gov"
  echo "# $($WASTE version)"
  echo "# NOTE: compare only rows with identical bytes_read."
} | tee "$OUT"

# Repeat 0 is a discarded warm-up: run 1 of a series reads low by up to 30%.
# Its rows are tagged so the median pass below skips them.
for rep in $(seq 0 "$REPS"); do
  if [ "$rep" = 0 ]; then
    echo "--- warm-up (discarded) ---" | tee -a "$OUT"
  else
    echo "--- repeat $rep ---" | tee -a "$OUT"
  fi
  for row in "${MATRIX[@]}"; do
    IFS='|' read -r name cpus thr <<< "$row"
    name=$(echo "$name" | xargs); cpus=$(echo "$cpus" | xargs); thr=$(echo "$thr" | xargs)
    sleep "$COOLDOWN"
    t_pre=$(ccd_temp)
    json=$(taskset -c "$cpus" "$WASTE" bench "$CONTAINER" --budget "$BUDGET" \
             -n "$NTOK" --threads "$thr" --json 2>&1 | grep -o '{.*}')
    t_post=$(ccd_temp)
    tps=$(echo "$json" | grep -oE '"tok_per_s":[0-9.]+'      | cut -d: -f2)
    hit=$(echo "$json" | grep -oE '"experts_hit":[0-9]+'     | cut -d: -f2)
    mis=$(echo "$json" | grep -oE '"experts_missed":[0-9]+'  | cut -d: -f2)
    br=$(echo  "$json" | grep -oE '"bytes_read":[0-9]+'      | cut -d: -f2)
    hr=$(awk -v h="${hit:-0}" -v m="${mis:-0}" 'BEGIN{t=h+m; if(t)printf "%.1f",100*h/t}')
    [ "$rep" = 0 ] && tag="  WARMUP" || tag=""
    printf "%-26s cpus %-20s thr %2d : %7s tok/s  hit %5s%%  Tccd1 %s->%s C  bytes_read %s%s\n" \
      "$name" "$cpus" "$thr" "${tps:-ERR}" "$hr" "${t_pre:-?}" "${t_post:-?}" "${br:-?}" "$tag" \
      | tee -a "$OUT"
  done
done

echo "=== medians ===" | tee -a "$OUT"
for row in "${MATRIX[@]}"; do
  IFS='|' read -r name cpus thr <<< "$row"
  name=$(echo "$name" | xargs)
  vals=$(grep -F "$name" "$OUT" | grep -v WARMUP | grep -oE ': +[0-9.]+ tok/s' | grep -oE '[0-9.]+' | sort -n)
  n=$(echo "$vals" | grep -c .)
  med=$(echo "$vals" | awk -v n="$n" '{a[NR]=$1} END{print (n%2)? a[(n+1)/2] : (a[n/2]+a[n/2+1])/2}')
  printf "%-26s median %7s tok/s   (%s)\n" "$name" "$med" "$(echo "$vals" | tr '\n' ' ')" | tee -a "$OUT"
done

echo "wrote $OUT"
