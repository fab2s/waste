#!/usr/bin/env bash
# run_all.sh — full clean pass, everything through the committed scripts.
#
# Writes to results/clean_<timestamp>/ so a re-run never overwrites earlier
# evidence. Brackets the whole thing with env snapshots so a reader can prove
# nothing drifted mid-run (governor reverting, DIMM speed, thermals, container
# identity, competing load).
#
#   sudo cpupower frequency-set -g performance    # resets on every reboot
#   DIMM_MTS=6000 ./run_all.sh
#
# Roughly 40 minutes. The placement matrix is the long pole (7 configs x 4 runs
# x 55 s including cooldowns).
#
# CUDA_IMAGE may be any CUDA >= 12.8 image (12.8 added sm_120); leave unset to
# skip gate 2.
#
# SPDX-License-Identifier: Apache-2.0
set -uo pipefail
cd "$(dirname "$0")"

STAMP=$(date +%Y%m%d_%H%M%S)
OUT="results/clean_$STAMP"
mkdir -p "$OUT"

WASTE="${WASTE:-../waste/waste}"
CONTAINER="${CONTAINER:-$HOME/ai/waste_containers/kimi-linear-48b.waste}"
CUDA_IMAGE="${CUDA_IMAGE:-flodl-cuda:12.8}"
CPUS="${CPUS:-0-5}"
THREADS="${THREADS:-6}"
NTOK="${NTOK:-512}"

say() { printf '\n=== %s ===\n' "$*" | tee -a "$OUT/run.log"; }
have() { command -v "$1" >/dev/null 2>&1; }

gov=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)
[ "$gov" = performance ] || echo "WARNING: governor is '$gov', not performance. It resets every reboot." | tee -a "$OUT/run.log"

say "0. environment (before)"
./env_snapshot.sh "$OUT/env_pre.txt" >/dev/null && echo "  -> $OUT/env_pre.txt" | tee -a "$OUT/run.log"

say "1. memory bandwidth ceiling — the denominator"
cc -O2 -fopenmp -march=native -o bw_stream bw_stream.c 2>/dev/null
{ echo "# DIMM_MTS=${DIMM_MTS:-unset}  governor=$gov"
  for n in 1 2 4 6 8 12 16 24; do
    OMP_NUM_THREADS=$n OMP_PROC_BIND=spread OMP_PLACES=cores ./bw_stream
  done
} | tee "$OUT/bw_stream.log" | tee -a "$OUT/run.log"

say "2. thread placement matrix"
# gate1_bench.sh's own OUT is a FILE, not a directory — pass an explicit path.
OUT="$OUT/placement_matrix.log" ./gate1_bench.sh -n "$NTOK" -r 3 2>&1 \
  | tail -12 | tee -a "$OUT/run.log"

say "3. DRAM lever, current DIMM speed, 5 repeats"
REPS=5 NTOK="$NTOK" CPUS="$CPUS" THREADS="$THREADS" ./gate1_levers.sh bandwidth 2>&1 \
  | grep -vE "^NEXT|^  - |^Do NOT|^READ|^$" | tee -a "$OUT/run.log"
mv -f results/lever_bandwidth_*.log "$OUT/dram_lever.log" 2>/dev/null || true

say "4. isolated lm_head + phase profile, 3 repeats"
{ echo "# lm_head.weight = 383385600 bytes (Q8G group 128, [163840,2304])"
  for i in 1 2 3; do
    sleep 10
    WASTE_PROFILE=1 WASTE_LOOKAHEAD=0 WASTE_CACHE_MB=20000 taskset -c "$CPUS" \
      ../waste/test_forward "$CONTAINER" 1008,10484,318,15383,387 /tmp/p.bin 45 2>&1 \
      | sed -n '/-- profile/,/accounted/p'
  done
} > "$OUT/lm_head_profile.log" 2>&1
awk '/lm_head/{n++; s=$2; c=$3; printf "  rep %d: lm_head %s s (%s of decode)\n", n, s, c}' \
  "$OUT/lm_head_profile.log" | tee -a "$OUT/run.log"

say "5. cache hit rate vs run length"
{ for n in 256 512 1024; do
    printf -- "-n %-5s " "$n"
    taskset -c "$CPUS" "$WASTE" bench "$CONTAINER" --budget 22G --threads "$THREADS" \
      -n "$n" --json 2>&1 | grep -o '{.*}'
  done
} | tee "$OUT/cache_hit_vs_length.log" | tee -a "$OUT/run.log"

say "6. gate 2 — PCIe / dispatch / expert stream"
if have docker && docker image inspect "$CUDA_IMAGE" >/dev/null 2>&1; then
  docker run --rm --gpus all --user "$(id -u):$(id -g)" --cpuset-cpus "$CPUS" \
    -v "$PWD:/w" -w /w "$CUDA_IMAGE" \
    bash -c "nvcc -O3 -arch=sm_120 -o gate2_pcie gate2_pcie.cu && ./gate2_pcie" 2>/dev/null \
    | sed -n '/device:/,$p' | tee "$OUT/gate2_pcie.log" | tee -a "$OUT/run.log"
  rm -f gate2_pcie
else
  echo "  skipped: CUDA image '$CUDA_IMAGE' not available" | tee -a "$OUT/run.log"
fi

say "7. gate 3 — GPUDirect Storage"
GDS=$(ls -d /usr/local/cuda*/gds/tools 2>/dev/null | head -1)
if [ -n "$GDS" ]; then
  "$GDS/gdscheck" -p 2>/dev/null > "$OUT/gdscheck.log"
  grep -E "NVMe +:|use_compat_mode|use_pci_p2pdma :|supports GDS|verification|WARN" \
    "$OUT/gdscheck.log" | tee -a "$OUT/run.log"
  { echo "modinfo nvidia_fs: $(modinfo nvidia_fs 2>&1 | head -1)"
    echo "driver: $(dpkg -l 2>/dev/null | awk '/nvidia-driver.*-open/{print $2, $3}')"
    echo "loaded: $(modinfo nvidia 2>/dev/null | awk '/^filename/{print $2}')"
    echo "cmdline: $(cat /proc/cmdline)"
  } > "$OUT/nvidia_fs_availability.log"
else
  echo "  skipped: gds-tools not installed" | tee -a "$OUT/run.log"
fi

say "8. environment (after) — diff against before to prove nothing drifted"
./env_snapshot.sh "$OUT/env_post.txt" >/dev/null
if diff -q <(grep -vE "^env_snapshot|C$|MHz" "$OUT/env_pre.txt") \
           <(grep -vE "^env_snapshot|C$|MHz" "$OUT/env_post.txt") >/dev/null; then
  echo "  environment stable (temps and clocks excluded)" | tee -a "$OUT/run.log"
else
  echo "  CHANGED — see diff below" | tee -a "$OUT/run.log"
  diff <(grep -vE "^env_snapshot|C$|MHz" "$OUT/env_pre.txt") \
       <(grep -vE "^env_snapshot|C$|MHz" "$OUT/env_post.txt") | head -20 | tee -a "$OUT/run.log"
fi

say "done — $OUT"
ls -1 "$OUT"
rm -f bw_stream
