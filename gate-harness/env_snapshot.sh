#!/usr/bin/env bash
# env_snapshot.sh — capture everything a WASTE throughput number depends on.
#
# A tok/s figure without this is not reproducible. Run it immediately before
# and after any measurement set; diff the two to prove nothing drifted.
#
#   ./env_snapshot.sh                     # to stdout
#   ./env_snapshot.sh results/env_pre.txt # to a file
#
# Needs sudo only for dmidecode (DIMM speed). Everything else is unprivileged;
# the DIMM section degrades to a warning rather than failing.
#
# SPDX-License-Identifier: Apache-2.0
set -uo pipefail
OUT="${1:-/dev/stdout}"
WASTE="${WASTE:-../waste/waste}"
CONTAINER="${CONTAINER:-$HOME/ai/waste_containers/kimi-linear-48b.waste}"

{
echo "=============================================================="
echo "env_snapshot  $(date -Is)  host $(hostname)"
echo "=============================================================="

echo
echo "--- kernel / distro ---"
uname -srmo
[ -r /etc/os-release ] && . /etc/os-release && echo "$PRETTY_NAME"

echo
echo "--- CPU ---"
lscpu | grep -E "^Model name|^CPU\(s\)|^Thread\(s\) per core|^Core\(s\) per socket|^Socket\(s\)|^NUMA node\(s\)"
echo "L3 / CCD groups (cores sharing an L3 — placement matters, see README):"
cat /sys/devices/system/cpu/cpu*/cache/index3/shared_cpu_list 2>/dev/null | sort -u | sed 's/^/  /'
echo "SIMD: $(lscpu | grep -o -E 'avx512[a-z0-9_]*' | sort -u | tr '\n' ' ')"

echo
echo "--- frequency policy (RESETS TO powersave ON EVERY REBOOT) ---"
echo "governor : $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)"
echo "amd_pstate: $(cat /sys/devices/system/cpu/amd_pstate/status 2>/dev/null || echo n/a)"
echo "EPP      : $(cat /sys/devices/system/cpu/cpufreq/policy0/energy_performance_preference 2>/dev/null || echo n/a)"
echo "clocks   : $(grep MHz /proc/cpuinfo | awk '{s+=$4; if($4>m)m=$4; n++} END{printf "avg %.0f MHz, max %.0f MHz (idle-biased if sampled at rest)", s/n, m}')"

echo
echo "--- memory ---"
free -h | head -2
if sudo -n dmidecode -t 17 >/dev/null 2>&1; then
  sudo -n dmidecode -t 17 | grep -E "^\s+(Size|Locator|Speed|Configured Memory Speed|Rank|Part Number|Manufacturer):" | sed 's/^/  /'
else
  echo "  (dmidecode needs sudo — run: sudo dmidecode -t 17 | grep -E 'Size|Speed|Part Number|Rank')"
  echo "  NOTE: 'Configured Memory Speed' below the kit's rating means EXPO/XMP is OFF."
fi

echo
echo "--- thermals ---"
for h in /sys/class/hwmon/hwmon*; do
  n=$(cat "$h/name" 2>/dev/null) || continue
  [ "$n" = "k10temp" ] || continue
  for f in "$h"/temp*_input; do
    lbl=$(cat "${f%_input}_label" 2>/dev/null || basename "$f")
    printf "  %-8s %.1f C\n" "$lbl" "$(echo "scale=1;$(cat "$f")/1000" | bc)"
  done
done
echo "  (Tccd1 vs Tccd2 asymmetry indicates the scheduler is favouring one CCD)"

echo
echo "--- storage holding the container ---"
df -h "$CONTAINER" 2>/dev/null | tail -1 | sed 's/^/  /'
for d in /sys/class/nvme/nvme*; do
  [ -e "$d" ] || continue
  dev=$(basename "$d")
  pci=$(readlink -f "$d/device" | grep -oE '[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9]' | tail -1)
  printf "  %-8s %s  link %s x%s\n" "$dev" \
    "$(cat "$d/model" 2>/dev/null | xargs)" \
    "$(cat "/sys/bus/pci/devices/$pci/current_link_speed" 2>/dev/null)" \
    "$(cat "/sys/bus/pci/devices/$pci/current_link_width" 2>/dev/null)"
done

echo
echo "--- engine + container ---"
if [ -x "$WASTE" ]; then
  "$WASTE" version
  "$WASTE" info "$CONTAINER" 2>/dev/null | sed 's/^/  /'
  echo "  plan --json:"
  "$WASTE" plan "$CONTAINER" --json 2>/dev/null | sed 's/^/    /'
  ( cd "$(dirname "$WASTE")" && git rev-parse --short HEAD 2>/dev/null | sed 's/^/  git: /' )
else
  echo "  WASTE binary not found at $WASTE (set WASTE=/path/to/waste)"
fi

echo
echo "--- competing load (should be near-idle for a valid measurement) ---"
ps -eo pcpu,comm --sort=-pcpu | head -6 | sed 's/^/  /'
} > "$OUT" 2>&1

[ "$OUT" != "/dev/stdout" ] && echo "wrote $OUT"
