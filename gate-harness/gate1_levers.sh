#!/usr/bin/env bash
# gate1_levers.sh — the two orthogonal levers that answer "what binds this?"
#
# Comparing a workload's achieved GB/s against a STREAM ceiling is INDIRECT:
# it needs an assumption about how much traffic a token costs, and STREAM is a
# dependency-free stream that a dependent-matvec chain cannot reach anyway.
#
# These two levers are direct. Each varies ONE thing and holds the other:
#
#   CLOCK lever      max-frequency cap, e.g. none <-> 3600 MHz
#                    varies compute (in-load core MHz), holds bandwidth fixed
#                    -> if tok/s does not move, NOT compute-bound
#                    NOTE: a governor toggle is NOT a clock lever on amd_pstate
#                    in active mode — both governors boost identically under
#                    sustained load (measured: powersave 5332 MHz vs
#                    performance 5327). Use `clockside` once per cap value and
#                    read the in-load clock line, which verifies the cap held.
#
#   DRAM lever       DDR5 speed, e.g. JEDEC 4800 <-> EXPO 6000
#                    varies DRAM speed, holds compute fixed
#                    -> if tok/s tracks it, DRAM-bound
#                    -> if tok/s does not move either, the limiter is
#                       dependency LATENCY, not throughput of any kind
#
#                    NOTE: a DIMM speed change moves BANDWIDTH *and* absolute
#                    CAS latency together (4800 CL40 ~= 16.7 ns, 6000 CL36
#                    = 12.0 ns). This lever therefore cannot separate the two.
#                    Report it as "DRAM-sensitive share", not "bandwidth-bound".
#
# Elasticity is the useful output, not a binary verdict: for a change of x% that
# yields y% throughput, the Amdahl-sensitive fraction is f where
#   1/(1+y) = (1-f) + f/(1+x)
# On this system: core clock f=0.84, DRAM f=0.23.
#
# The bandwidth lever needs a BIOS change and a reboot, so this script runs one
# side and tells you what to do next. Everything is pinned and fixed-length so
# the two sides are comparable; see gate1_bench.sh for why that matters.
#
#   ./gate1_levers.sh clockside  # one side of the clock lever, at the current cap
#   ./gate1_levers.sh bandwidth  # runs current DIMM speed, tags result with it
#   ./gate1_levers.sh clock      # governor toggle — invalid on amd_pstate active
#
# SPDX-License-Identifier: Apache-2.0
set -uo pipefail
cd "$(dirname "$0")"

MODE="${1:-}"
[ "$MODE" = "clock" ] || [ "$MODE" = "bandwidth" ] || [ "$MODE" = "clockside" ] || {
  echo "usage: $0 {clock|bandwidth|clockside}" >&2
  echo "  clockside: one series at the CURRENT governor, for machines where" >&2
  echo "  sudo needs a password — set the governor by hand, run this, repeat." >&2
  exit 2; }

WASTE="${WASTE:-../waste/waste}"
CONTAINER="${CONTAINER:-$HOME/ai/waste_containers/kimi-linear-48b.waste}"
BUDGET="${BUDGET:-22G}"
NTOK="${NTOK:-512}"
REPS="${REPS:-3}"
# One compute thread per CPU, all inside one CCD: measured as both the fastest
# and the most stable configuration on the 9900X. Constant across both sides of
# every lever.
CPUS="${CPUS:-0-5}"
THREADS="${THREADS:-6}"
mkdir -p results

one_run() {
  local json tps br
  sleep 15
  json=$(taskset -c "$CPUS" "$WASTE" bench "$CONTAINER" --budget "$BUDGET" \
           -n "$NTOK" --threads "$THREADS" --json 2>&1 | grep -o '{.*}')
  tps=$(echo "$json" | grep -oE '"tok_per_s":[0-9.]+' | cut -d: -f2)
  br=$(echo  "$json" | grep -oE '"bytes_read":[0-9]+' | cut -d: -f2)
  echo "$tps $br"
}

series() {  # label
  local label="$1" vals="" brs=""
  # Discarded warm-up: run 1 of a series reads low by up to 30%.
  read -r tps br <<< "$(one_run)"
  printf "  %-34s %8s tok/s  bytes_read %s  (warm-up, discarded)\n" "$label" "$tps" "$br"
  for _ in $(seq 1 "$REPS"); do
    read -r tps br <<< "$(one_run)"
    vals="$vals $tps"; brs="$brs $br"
    printf "  %-34s %8s tok/s  bytes_read %s\n" "$label" "$tps" "$br"
  done
  local med
  med=$(echo "$vals" | tr ' ' '\n' | grep . | sort -n | awk '{a[NR]=$1} END{print (NR%2)? a[(NR+1)/2] : (a[NR/2]+a[NR/2+1])/2}')
  echo "  -> $label MEDIAN: $med tok/s"
  # every bytes_read must match, or the comparison is void
  if [ "$(echo "$brs" | tr ' ' '\n' | grep . | sort -u | wc -l)" != "1" ]; then
    echo "  !! bytes_read differed across repeats — runs did different work, RESULT VOID"
  fi
}

clk_now() { grep MHz /proc/cpuinfo | awk '{s+=$4;n++} END{printf "%.0f",s/n}'; }

# Clocks must be sampled DURING the load: post-run (and pre-run) /proc/cpuinfo
# returns idle values. This samples the pinned cpuset every 7 s in the background
# for the whole series; the median of the samples lands inside a bench run, since
# each rep is ~15 s cooldown + 35 s or more of load.
clk_probe_start() {  # outfile
  local cpus_list out="$1"
  cpus_list=$(eval echo "$(echo "$CPUS" | sed 's/\([0-9]\+\)-\([0-9]\+\)/{\1..\2}/g; s/,/ /g')")
  ( while :; do
      local s=0 n=0 c
      for c in $cpus_list; do
        s=$((s + $(cat /sys/devices/system/cpu/cpu"$c"/cpufreq/scaling_cur_freq)))
        n=$((n + 1))
      done
      echo $((s / n / 1000)) >> "$out"
      sleep 7
    done ) &
  CLK_PROBE_PID=$!
}
clk_probe_stop() {  # outfile -> "median MHz over N samples"
  kill "$CLK_PROBE_PID" 2>/dev/null; wait "$CLK_PROBE_PID" 2>/dev/null
  sort -n "$1" | awk '{a[NR]=$1} END{if(NR) printf "%d MHz in-load median over %d samples", a[int((NR+1)/2)], NR}'
}
dimm_now() {
  # dmidecode needs root. When it is unavailable, pass DIMM_MTS=6000 so the log
  # is still labelled with the speed the run was made at — an unlabelled lever
  # measurement is useless, since the whole point is comparing two speeds.
  [ -n "${DIMM_MTS:-}" ] && { echo "$DIMM_MTS"; return; }
  sudo -n dmidecode -t 17 2>/dev/null \
    | grep -m1 "Configured Memory Speed" | grep -oE '[0-9]+' || echo "UNKNOWN-set-DIMM_MTS"
}

OUT="results/lever_${MODE}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee "$OUT") 2>&1

echo "# gate1_levers $MODE  $(date -Is)"
echo "# $($WASTE version)"
echo "# pinned cpus=$CPUS threads=$THREADS n=$NTOK reps=$REPS"
echo "# DIMM configured speed: $(dimm_now) MT/s"

if [ "$MODE" = "clockside" ]; then
  GOV=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)
  echo
  echo "== CLOCK LEVER, one side (compute varies, bandwidth fixed) =="
  echo "This side runs at the CURRENT governor: $GOV"
  # On amd_pstate in active mode BOTH governors boost to ~5.3 GHz under sustained
  # load (measured: powersave 5332 MHz in-load), so the governor is NOT a clock
  # lever there. The lever that works is a max-frequency cap:
  #   sudo cpupower frequency-set -u 3600MHz
  # The in-load probe below verifies whether the intended clock actually held.
  echo "scaling_max_freq: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq) kHz"
  CLK_SAMPLES=$(mktemp)
  clk_probe_start "$CLK_SAMPLES"
  series "cap=$(( $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq) / 1000 ))MHz"
  echo "  in-load clocks: $(clk_probe_stop "$CLK_SAMPLES")"
  rm -f "$CLK_SAMPLES"
  cat <<'EOF'

NEXT: change ONLY the max-frequency cap and re-run this exact command.
  sudo cpupower frequency-set -u 3600MHz      # capped side
  sudo cpupower frequency-set -u <cpuinfo_max_freq>   # uncapped side
Check the in-load clock line on BOTH sides — it is the proof the lever threw.
READ: tok/s tracking the in-load clock means core-clock-bound; tok/s flat while
      the in-load clock moved ~30%+ means not compute-bound.
EOF
elif [ "$MODE" = "clock" ]; then
  echo
  echo "== CLOCK LEVER (compute varies, bandwidth fixed) =="
  for g in powersave performance; do
    if ! sudo -n cpupower frequency-set -g "$g" >/dev/null 2>&1; then
      echo "  cannot set governor '$g' without sudo. Run by hand:"
      echo "    sudo cpupower frequency-set -g $g"
      echo "  then re-run this script."
      exit 1
    fi
    sleep 3
    echo "governor=$g  avg clock $(clk_now) MHz"
    series "governor=$g"
  done
  echo
  echo "READ: if the two medians are within a couple of percent while clocks"
  echo "      differ by ~20%, the path is NOT compute-bound."
  sudo -n cpupower frequency-set -g performance >/dev/null 2>&1 || true
else
  echo
  echo "== BANDWIDTH LEVER (bandwidth varies, compute fixed) =="
  echo "This side runs at the CURRENT DIMM speed: $(dimm_now) MT/s"
  series "dimm=${DIMM_MTS:-$(dimm_now)}MT/s"
  cat <<'EOF'

NEXT: change ONLY the DIMM speed and re-run this exact command.
  - reboot into BIOS, toggle EXPO/XMP (or set the speed manually)
  - verify with: sudo dmidecode -t 17 | grep "Configured Memory Speed"
  - confirm FCLK ended up sensible (~2000-2100 MHz for DDR5-6000, 1:1 UCLK)
  - re-set the governor: sudo cpupower frequency-set -g performance
  - re-run: ./gate1_levers.sh bandwidth
  - also re-run ./bw_stream to get the new ceiling

Do NOT change anything else between the two sides — not the drive holding the
container, not the thread pinning, not -n. One variable at a time.

READ: if tok/s tracks the bandwidth change, bandwidth-bound. If it does not
      move on EITHER lever, the limiter is dependency latency.
EOF
fi
