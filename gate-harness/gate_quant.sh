#!/usr/bin/env bash
# gate_quant.sh — compare two expert quantizations of the same model.
#
# The gate 2 conclusion (a discrete GPU loses on the per-token expert transfer)
# holds only while the expert bank does not fit in VRAM. A lower-bit container is
# the one configuration that inverts it, so the question "does it fit, and at what
# cost" needs measuring rather than asserting.
#
# Four things get measured, because any one of them alone is misleading:
#
#   FOOTPRINT   expert bank + trunk + state + scratch against usable VRAM.
#               Bank size does not scale with bits alone: indices scale with
#               stages, the per-row f16 scales do not, and index blocks are padded.
#   FIDELITY    reconstruction error against the source weights, plus logit
#               divergence over a fixed prompt.
#   THROUGHPUT  at equal --budget AND at a record-scaled budget. Equal budget is
#               the deployment case but confounds the comparison: smaller records
#               mean more of them fit, so the cache hit rate rises and traffic
#               falls by more than the record size alone. The scaled budget holds
#               cache capacity constant in RECORDS, isolating bytes-per-record.
#   TRAFFIC     per-token bytes, against what the DRAM elasticity predicts.
#
#   ./gate_quant.sh [container-a] [container-b]
#
# SPDX-License-Identifier: Apache-2.0
set -uo pipefail
cd "$(dirname "$0")"

A="${1:-$HOME/ai/waste_containers/kimi-linear-48b.waste}"
B="${2:-$HOME/ai/waste_containers/kimi-linear-48b-vq2r.waste}"
WASTE="${WASTE:-../waste/waste}"
TESTFWD="${TESTFWD:-../waste/test_forward}"
SRC="${SRC:-/data/ssd/staging/kimi-linear-48b}"
PY="${PY:-/home/fab2s/src/fab2s/ai/waste-venv/bin/python}"
VERIFY="${VERIFY:-../waste/tools/verify_container.py}"
IDS="${IDS:-1008,10484,318,15383,387}"
NTOK="${NTOK:-512}"
BUDGET="${BUDGET:-22G}"
CPUS="${CPUS:-0-5}"
THREADS="${THREADS:-6}"
VRAM_GIB="${VRAM_GIB:-15.5}"
REPS="${REPS:-3}"

for f in "$A" "$B"; do [ -d "$f" ] || { echo "no such container: $f" >&2; exit 2; }; done

STAMP=$(date +%Y%m%d_%H%M%S)
OUT="results/quant_${STAMP}"
mkdir -p "$OUT"
exec > >(tee "$OUT/quant_compare.log") 2>&1

LA=$(basename "$A" .waste); LB=$(basename "$B" .waste)
echo "# gate_quant  $(date -Is)"
echo "# A=$A"
echo "# B=$B"
echo "# $($WASTE version)"
echo

# ---------------------------------------------------------------- footprint
echo "## Footprint"
echo
echo "| | $LA | $LB |"
echo "|---|---|---|"
for c in "$A" "$B"; do
  "$WASTE" plan "$c" --json 2>/dev/null | grep -o '{.*}' > "$OUT/plan_$(basename "$c" .waste).json"
done
"$PY" - "$A" "$B" "$OUT" "$VRAM_GIB" <<'PY'
import json, os, sys
a, b, out, vram = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
GI = 1024**3
rows = {}
for c in (a, b):
    lab = os.path.basename(c).replace(".waste", "")
    m = json.load(open(os.path.join(c, "manifest.json")))
    bank = sum(v["bytes"] for v in m["layers"].values())
    nrec = sum(v["experts"] for v in m["layers"].values())
    per = bank / nrec
    q = m["expert_quant"]
    p = json.load(open(os.path.join(out, f"plan_{lab}.json")))
    resident = p["trunk_bytes"] + p["state_bytes"] + p["scratch_bytes"]
    rows[lab] = dict(fmt=q["fmt"], stages=q["stages"], bpw=q["bits_per_weight"],
                     layers=len(m["layers"]), bank=bank, per=per,
                     resident=resident, dev=bank + resident,
                     floor=p["floor_bytes"], rec=p["recommended_bytes"])
la, lb = list(rows)
A_, B_ = rows[la], rows[lb]
def row(name, fmt, key=None, f=lambda v: v):
    va = f(A_[key]) if key else None; vb = f(B_[key]) if key else None
    print(f"| {name} | {fmt.format(va)} | {fmt.format(vb)} |")
row("expert format", "{}", "fmt")
row("residual stages", "{}", "stages")
row("bits per weight", "{}", "bpw")
row("expert bank", "{:.2f} GiB", "bank", lambda v: v / GI)
row("per expert record", "{:.3f} MiB", "per", lambda v: v / 1024**2)
row("resident (trunk+state+scratch)", "{:.2f} GiB", "resident", lambda v: v / GI)
row("total on device", "{:.2f} GiB", "dev", lambda v: v / GI)
va, vb = A_["dev"] / GI, B_["dev"] / GI
print(f"| fits in {vram} GiB VRAM | "
      f"**{'YES' if va <= vram else 'NO'}** ({vram - va:+.2f} GiB) | "
      f"**{'YES' if vb <= vram else 'NO'}** ({vram - vb:+.2f} GiB) |")
print()
print(f"Bank ratio {B_['bank']/A_['bank']:.4f} against a bits-per-weight ratio of "
      f"{B_['bpw']/A_['bpw']:.4f} — the difference is the per-row f16 scales and "
      f"index-block padding, which do not scale with stages.")
PY

# ------------------------------------------------------- reconstruction error
echo
echo "## Reconstruction error vs source weights"
echo
if [ -d "$SRC" ] && [ -f "$VERIFY" ]; then
  for c in "$A" "$B"; do
    lab=$(basename "$c" .waste)
    "$PY" "$VERIFY" --container "$c" --src "$SRC" > "$OUT/verify_$lab.log" 2>&1
    errs=$(grep -oE "rel err +[0-9.]+%" "$OUT/verify_$lab.log" | grep -oE "[0-9.]+")
    if [ -n "$errs" ]; then
      echo "$errs" | awk -v l="$lab" '{s+=$1; if($1>mx)mx=$1; n++}
        END{printf "- **%s**: mean %.2f%%, max %.2f%% over %d tensors\n", l, s/n, mx, n}'
    else
      echo "- **$lab**: no rel-err lines — see \`$OUT/verify_$lab.log\`"
    fi
    grep -qE "PASS|round-trips" "$OUT/verify_$lab.log" && echo "  round-trip: PASS" \
      || echo "  round-trip: see log"
  done
else
  echo "Skipped: source shards or verify_container.py not found."
fi

# ------------------------------------------------------------ logit fidelity
echo
echo "## Logit fidelity on a fixed prompt"
echo
echo "Prompt ids \`$IDS\`, greedy, same pinning."
echo
FWD_OK=1
for c in "$A" "$B"; do
  lab=$(basename "$c" .waste)
  taskset -c "$CPUS" "$TESTFWD" "$c" "$IDS" "$OUT/logits_$lab.bin" 16 \
    > "$OUT/forward_$lab.log" 2>&1 || FWD_OK=0
done
if [ "$FWD_OK" = 1 ] && [ -s "$OUT/logits_$LA.bin" ] && [ -s "$OUT/logits_$LB.bin" ]; then
  "$PY" ./logit_diff.py "$OUT/logits_$LA.bin" "$OUT/logits_$LB.bin" --labels "$LA" "$LB"
  echo
  echo "Greedy continuations (first divergence is what matters). The prefill argmax is"
  echo "the first predicted token and is printed separately by test_forward, so it is"
  echo "prepended here — the generation list starts at the token after it:"
  echo '```'
  for c in "$A" "$B"; do
    lab=$(basename "$c" .waste)
    printf '%-34s ' "$lab"
    grep -oE 'argmax [0-9]+' "$OUT/forward_$lab.log" | head -1 | awk '{printf "%s ", $2}'
    grep -oE '^\s+\[[ 0-9]+\] +[0-9]+' "$OUT/forward_$lab.log" \
      | awk '{printf "%s ", $NF}'
    echo
  done
  echo '```'
else
  echo "test_forward failed — see \`$OUT/forward_*.log\`."
fi

# ---------------------------------------------------------------- throughput
echo
echo "## Throughput"
echo
# Scale the second container's budget by its record-size ratio so the cache holds
# the same NUMBER of expert records. Without this, the smaller container simply
# gets a bigger cache and the comparison measures hit rate, not bytes.
SCALED=$("$PY" - "$A" "$B" "$BUDGET" <<'PY'
import json, os, sys, re
a, b, bud = sys.argv[1], sys.argv[2], sys.argv[3]
def per(c):
    m = json.load(open(os.path.join(c, "manifest.json")))
    bank = sum(v["bytes"] for v in m["layers"].values())
    return bank / sum(v["experts"] for v in m["layers"].values())
mult = {"G": 1024**3, "M": 1024**2, "K": 1024}
mo = re.match(r"([0-9.]+)([GMK]?)", bud)
n = float(mo.group(1)) * mult.get(mo.group(2), 1)
print(f"{int(n * per(b) / per(a))}")
PY
)
echo "Equal budget \`$BUDGET\`; record-scaled budget for $LB is $SCALED bytes."
echo
echo "| container | budget | median tok/s | hit rate | bytes_read | GB/token |"
echo "|---|---|---|---|---|---|"
bench_series() {  # container budget label
  local c="$1" bud="$2" vals="" j
  taskset -c "$CPUS" "$WASTE" bench "$c" --budget "$bud" -n "$NTOK" \
    --threads "$THREADS" --json >/dev/null 2>&1   # discarded warm-up
  for _ in $(seq 1 "$REPS"); do
    sleep 10
    j=$(taskset -c "$CPUS" "$WASTE" bench "$c" --budget "$bud" -n "$NTOK" \
          --threads "$THREADS" --json 2>&1 | grep -o '{.*}')
    echo "$j" >> "$OUT/bench_$3.jsonl"
    vals="$vals $(echo "$j" | grep -oE '"tok_per_s":[0-9.]+' | cut -d: -f2)"
  done
  echo "$vals" | tr ' ' '\n' | grep . | sort -n \
    | awk '{a[NR]=$1} END{print (NR%2)? a[(NR+1)/2] : (a[NR/2]+a[NR/2+1])/2}'
}
report_row() {  # label tag budget
  local med hit miss br
  med=$(bench_series "$2" "$3" "$1")
  # Do NOT delete commas here: they are the field separators. Deleting them first
  # runs the fields together ("tokens:512tok_per_s:15.99") and every lookup misses.
  read -r hit miss br <<< "$(tail -1 "$OUT/bench_$1.jsonl" | tr -d '"{}' | tr ':,' ' ' \
    | awk '{for(i=1;i<NF;i++){if($i=="experts_hit")h=$(i+1); if($i=="experts_missed")m=$(i+1); if($i=="bytes_read")b=$(i+1)}} END{print h, m, b}')"
  awk -v l="$1" -v bud="$3" -v m="$med" -v h="$hit" -v mi="$miss" -v b="$br" -v n="$NTOK" \
    'BEGIN{printf "| %s | %s | **%.4f** | %.2f%% | %s | %.3f |\n", l, bud, m, 100*h/(h+mi), b, b/n/1e9}'
}
report_row "$LA"          "$A" "$BUDGET"
report_row "$LB"          "$B" "$BUDGET"
report_row "${LB}-scaled" "$B" "$SCALED"
echo
echo "\`bytes_read\` is disk traffic, not memory traffic: at a high hit rate most"
echo "per-token bytes are re-reads from the RAM cache and never touch the drive."
echo
echo "---"
echo "Raw logs: \`$OUT/\`"
