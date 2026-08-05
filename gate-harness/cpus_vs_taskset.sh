#!/usr/bin/env bash
# cpus_vs_taskset.sh — does in-process affinity (--cpus, 0.6.5) reach the same
# cross-CCD penalty as pinning the whole process with taskset?
#
# Asked by the maintainer on sqliteai/waste#23, who has no multi-CCD machine. The two
# are NOT equivalent by construction: `--cpus` binds the compute pool and the calling
# thread, but deliberately leaves the expert cache's reader threads unbound — they sit
# blocked in pread, and putting them on the same CPUs as the kernels they feed is
# contention for nothing. `taskset` constrained those readers too. So:
#
#   --cpus == taskset   -> the readers never mattered
#   --cpus <  taskset   -> the readers did; WASTE_IO_THREADS=0 (synchronous reads)
#                          should then close the gap and prove it
#   --cpus >  taskset   -> the readers are BETTER off free to use the other die,
#                          which is its own finding
#
# Both methods are re-measured in ONE session rather than comparing against an earlier
# fresh-boot baseline: the page cache and session age move absolute tok/s by more than
# the effect here, and a within-session ratio does not care.
#
# ROUND-MAJOR on purpose. This machine produces round-scoped low excursions — the
# maintainer's own reading of our data, and sharper than ours: a low round is low across
# every configuration in it, not in scattered runs. Interleaving by round means such a
# round shifts all four arms together and the ratio still holds.
#
#   ./cpus_vs_taskset.sh [-r reps] [-n tokens]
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
IO_THREADS="${IO_THREADS:-}"      # set to 0 to test the reader-thread hypothesis
while getopts "r:n:" o; do case $o in r) REPS=$OPTARG;; n) NTOK=$OPTARG;; esac; done

# label|method|cpuset   — same two cpusets, each by both methods
MATRIX=(
  "taskset 1 CCD    |taskset|0-5"
  "--cpus  1 CCD    |cpus   |0-5"
  "taskset SPLIT 3+3|taskset|0-2,6-8"
  "--cpus  SPLIT 3+3|cpus   |0-2,6-8"
)

OUT="results/cpus_vs_taskset_$(date +%Y%m%d_%H%M%S).log"
mkdir -p results
exec > >(tee "$OUT") 2>&1

echo "# cpus_vs_taskset  $(date -Is)"
echo "# $($WASTE version)"
echo "# threads=$THREADS n=$NTOK budget=$BUDGET reps=$REPS cooldown=${COOLDOWN}s"
echo "# WASTE_IO_THREADS=${IO_THREADS:-<default>}"
echo "# governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor), max $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq) kHz"
echo "# mem: $(free -g | awk '/Mem:/{print $2" GiB total, "$7" GiB available"}')"
echo

run_one() {  # method cpuset -> "tps bytes"
  local json
  sleep "$COOLDOWN"
  if [ "$1" = "taskset" ]; then
    json=$(${IO_THREADS:+env WASTE_IO_THREADS=$IO_THREADS} \
           taskset -c "$2" "$WASTE" bench "$CONTAINER" --budget "$BUDGET" \
             -n "$NTOK" --threads "$THREADS" --json 2>&1 | grep -o '{.*}')
  else
    json=$(${IO_THREADS:+env WASTE_IO_THREADS=$IO_THREADS} \
           "$WASTE" bench "$CONTAINER" --budget "$BUDGET" \
             -n "$NTOK" --threads "$THREADS" --cpus "$2" --json 2>&1 | grep -o '{.*}')
  fi
  echo "$(echo "$json" | grep -oE '"tok_per_s":[0-9.]+' | cut -d: -f2)" \
       "$(echo "$json" | grep -oE '"bytes_read":[0-9]+' | cut -d: -f2)"
}

for rep in $(seq 0 "$REPS"); do
  [ "$rep" = 0 ] && echo "--- warm-up round (discarded) ---" || echo "--- round $rep ---"
  for row in "${MATRIX[@]}"; do
    IFS='|' read -r name meth cpus <<< "$row"
    name=$(echo "$name" | xargs); meth=$(echo "$meth" | xargs); cpus=$(echo "$cpus" | xargs)
    read -r tps br <<< "$(run_one "$meth" "$cpus")"
    tag=""; [ "$rep" = 0 ] && tag="  WARMUP"
    printf "%-18s %-8s %-9s : %8s tok/s  bytes_read %s%s\n" \
           "$name" "$meth" "$cpus" "${tps:-FAIL}" "${br:-?}" "$tag"
  done
done

echo
echo "=== medians (warm-up excluded) ==="
med_of() { grep -F "$1" "$OUT" | grep -v WARMUP | grep -oE ': +[0-9.]+ tok/s' \
           | grep -oE '[0-9.]+' | sort -n \
           | awk '{a[NR]=$1} END{if(NR) printf "%.4f", (NR%2)? a[(NR+1)/2] : (a[NR/2]+a[NR/2+1])/2}'; }
declare -A M
for row in "${MATRIX[@]}"; do
  IFS='|' read -r name _ _ <<< "$row"; name=$(echo "$name" | xargs)
  M[$name]=$(med_of "$name")
  printf "  %-18s %s tok/s\n" "$name" "${M[$name]:-n/a}"
done

echo
echo "=== cross-CCD penalty, computed within each METHOD ==="
awk -v t1="${M[taskset 1 CCD]}" -v ts="${M[taskset SPLIT 3+3]}" \
    -v c1="${M[--cpus  1 CCD]}" -v cs="${M[--cpus  SPLIT 3+3]}" 'BEGIN{
  if (t1>0) printf "  taskset : %8.4f -> %8.4f  = %+.1f%%\n", t1, ts, 100*(ts/t1-1)
  if (c1>0) printf "  --cpus  : %8.4f -> %8.4f  = %+.1f%%\n", c1, cs, 100*(cs/c1-1)
  if (t1>0 && c1>0) {
    printf "\n  one-CCD absolute, --cpus vs taskset: %+.1f%%\n", 100*(c1/t1-1)
    printf "  split    absolute, --cpus vs taskset: %+.1f%%\n", 100*(cs/ts-1)
  }}'
echo
echo "READ: equal penalties mean the unbound reader threads never mattered. A smaller"
echo "      --cpus penalty points at those readers — re-run with IO_THREADS=0 to test."
echo
awk '/bytes_read/{for(i=1;i<=NF;i++) if($i=="bytes_read") print $(i+1)}' "$OUT" \
  | sort -u | awk '{print "bytes_read: " $1} END{if(NR!=1) print "!! bytes_read DIFFERED — comparison void"}'
echo "Raw log: $OUT"
