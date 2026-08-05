# Gate measurements for sqliteai/waste issue #11

`MANIFEST.md` maps every published figure to the log it came from.

Reproducibility package for [sqliteai/waste#11](https://github.com/sqliteai/waste/issues/11),
covering gates 1, 2 and 3 on a consumer desktop.

**Summary.** The CPU path is not DRAM-bandwidth-bound (23% DRAM-sensitive, 32% of
the streaming ceiling, and the ratio worsens as bandwidth rises); **~84% of decode
time scales with the core clock** — dependent gather chains at cache latency, not
SIMD arithmetic. A discrete GPU is genuinely faster on a large contiguous matvec — 6.25× on
`lm_head` including the full PCIe round trip — but the 570 MB/token expert
stream must cross PCIe at 28.8 GB/s, which is **slower than this CPU's own RAM
at 63–80 GB/s**. GPUDirect Storage cannot remove that hop on consumer hardware,
and would be bounded by a 2% cache-miss rate even if it could. The 2-bit container
small enough to live entirely in VRAM was built and measured: it fits with 3.25 GiB
spare, is 7.7% *slower* on the CPU, and lands at the 33% reconstruction error the
project's own Gate 3 rules unsafe — so the gate-2 conclusion holds at every
configuration that meets that bar.

Gate 1's question as posed:

> **Is the x86 CPU path bandwidth-bound too?** The Metal argument turns on this
> and it has never been measured on x86. If the AVX-512 path is *not* at memory
> bandwidth, there is headroom on the host and the accelerator case gets
> weaker, not stronger.

Everything here runs unprivileged except two `sudo` calls — `dmidecode` for DIMM
speed and `cpupower` for the governor — both of which degrade to a warning.

## Test system

| | |
|---|---|
| CPU | AMD Ryzen 9 9900X, Zen 5, 12C/24T, **two 6-core CCDs with separate 32 MB L3** |
| SIMD | full AVX-512 incl. VNNI + BF16 → engine reports `backend AVX-512` |
| RAM | 2×16 GB DDR5, single-rank, dual-channel, Corsair CMK32GX5M2E6000Z36 |
| | rated 6000 CL36; **both JEDEC 4800 and EXPO 6000 measured**, one fresh boot each, as the DRAM lever |
| Model | Kimi-Linear-48B-A3B-Instruct, VQ3R container, 18 GB, 49.12 B total / 3.11 B active per token |
| OS | Ubuntu 26.04, kernel 7.0 |

`LEARNED.md` §48 records gate 1 from the dual-EPYC run. This package adds
**AVX-512** (Zen 3 has none), a different model, and the **aggregate** decode step
measured with resource levers rather than one isolated kernel — which is where the
two diverge: the kernel is bandwidth-bound, the aggregate is not.

## Scripts

| file | purpose |
|---|---|
| `env_snapshot.sh` | captures everything a tok/s number depends on |
| `bw_stream.c` | achievable memory bandwidth ceiling, thread-scannable — the denominator |
| `gate1_bench.sh` | decode throughput under pinned thread placement |
| `gate1_levers.sh` | the clock lever and the DRAM-speed lever |
| `gate2_pcie.cu` | dispatch floor, two matvec shapes, expert-stream H2D |
| `gate_quant.sh` | compares two expert quantizations: VRAM footprint, fidelity, throughput |
| `logit_diff.py` | top-1 / top-k / KL / rel-L2 between two `test_forward` logit dumps |
| `extract_expert.py` | dumps one expert record's VQ payload, codebooks and a CPU reference |
| `gate2_vqdecode.cu` | GPU residual-VQ expert matvec, two algorithms, checked against that reference |
| `run_all.sh` | full clean pass into `results/clean_<stamp>/`, env-bracketed |
| `mkreport.sh` | renders a results dir as paste-ready markdown tables; given two dirs, also derives the DRAM lever's elasticity |

```sh
sudo cpupower frequency-set -g performance     # resets on every reboot
cc -O2 -fopenmp -march=native -o bw_stream bw_stream.c
for n in 1 2 4 6 8 12 16 24; do
  OMP_NUM_THREADS=$n OMP_PROC_BIND=spread OMP_PLACES=cores ./bw_stream
done
./env_snapshot.sh results/env_pre.txt
./gate1_bench.sh -n 1024 -r 3
./gate1_levers.sh clockside                    # clock lever: run once per max-freq cap
./env_snapshot.sh results/env_post.txt
```

Configurable via `WASTE`, `CONTAINER`, `BUDGET`, `NTOK`, `CPUS`, `THREADS`,
`COOLDOWN`.

## Measurement requirements

These are not optional. Each one changes the result by more than the effect
being measured.

**Pin threads tightly — one CPU per compute thread, all within one CCD.** On a
multi-CCD part the scheduler's placement varies more between runs than the
thread count does, so an unpinned scan measures the scheduler rather than the
engine. Tight pinning is also fastest: giving 6 compute threads 12 or 24 CPUs
instead of 6 costs 9–13%, because threads then migrate and lose locality.

**Cool down between runs** (15 s suffices here). Back-to-back full-load runs
drift monotonically downward, and that drift is easily mistaken for a
thread-count effect.

**Hold `-n` fixed across a comparison.** `--threads` also sizes the
reader/prefetch pool, so at low token counts the cold ramp dominates and the
ranking between thread counts inverts. Never compare across different `-n`.

**Use `-n 1024` or more.** Cache misses are unique-expert first touches — a
fixed cost — so the hit rate rises with run length: 94.0% at `-n 256`, 96.5% at
512, 98.1% at 1024. `--learn` does not reduce them; the 18.76 GB cache already
exceeds the 17.75 GB (16.53 GiB) expert set, so capacity is not the constraint. At 98.1% the
disk accounts for ~5% of wall time, which is the closest this engine gets to a
pure CPU measurement.

**Verify `bytes_read` is identical before comparing throughput.** If it differs,
the runs did different work and the comparison is void. Every script prints it.

**Discard the first run of a series.** Run 1 reads low by up to 30%.

**Take both sides of a lever from the same script.** Identical configuration is not
sufficient. At matching pinning, `-n`, container and `bytes_read`, a series produced
by a different harness sat 1.6% off — enough to shift a derived Amdahl fraction by a
third. A lever that spans a reboot should also have each side measured on a freshly
booted machine: series taken minutes after boot span under 0.6%, against 4.2% for
the same configuration measured hours into a session.

**Sample clocks during the run, not after.** Post-run `/proc/cpuinfo` returns
idle values and is meaningless. On `amd_pstate` in active mode the governor is not
a clock lever either — powersave boosts to 5332 MHz in-load against performance's
5327 — so a clock lever must be a max-frequency cap, verified in-load on both sides
(`gate1_levers.sh clockside` does the verification).

## Gate 1 — is the x86 CPU path bandwidth-bound?

### Memory bandwidth ceiling — dual-channel, both DIMM speeds

Matched scans, one thread list, one script, each taken on a freshly booted machine:

| threads | READ GB/s @4800 | READ GB/s @6000 |
|---|---|---|
| 1 | 21.8 | 22.2 |
| 2 | 41.2 | 42.5 |
| 4 | 53.8 | 70.7 |
| **6** | **63.4** | **79.8** |
| 8 | 51.0 | 61.0 |
| 12 | 48.3 | 58.6 |
| 16 | 48.9 | 56.7 |
| 24 | 48.8 | 58.1 |

Against 76.8 and 96.0 GB/s theoretical those peaks are **83% efficiency**.
Bandwidth peaks at 6 threads — one CCD's worth of cores — at both speeds, and
falls by 19–27% at 24 threads.

**At 1 thread the DIMM speed buys +1.8%; at 6 threads it buys +25.9%.** A single
Zen 5 core cannot saturate DRAM, so single-threaded readings are latency-limited
and useless as a ceiling.

**Take the peak as a maximum over repeated readings, not a single scan.** Readings
at a fixed thread count vary one-sided — up to 10% low, never high — so a lone scan
can understate the ceiling. At 6000/6 threads, five repeats give 76.6–79.8 GB/s.
`mkreport.sh` applies this rule over every `bw_stream*.log` in a results directory.

### Clock lever — ~84% of decode time scales with the core clock

A max-frequency cap is the lever; the governor is not one. **On `amd_pstate` in
active mode both governors boost identically under sustained load** — powersave
5332 MHz in-load against performance's 5327 — so a governor toggle compares
idle-clock labels on same-speed runs. Clocks below are in-load medians sampled
over the pinned cpuset every 7 s for the whole series (`clockside` mode).

Both sides on one boot, governor `performance`, only `scaling_max_freq` changed,
`bytes_read` identical at 15244357632 throughout:

| cap | in-load clock | samples (tok/s) | median |
|---|---|---|---|
| 3600 MHz | 3629 MHz | 11.7116, 11.7297, 11.7718 | 11.7297 |
| none (5662 MHz ceiling) | 5327 MHz | 15.7069, 15.9939, 16.0271 | **15.9939** |

**+46.8% in-load clock → +36.4% throughput.**

### DRAM lever — of the order of 23% of decode time is DRAM-sensitive

Same binary, same container, same script, same pinning (`cpus 0-5`, 6 threads,
`-n 512`), `bytes_read` identical at 15244357632 across all 12 runs. Each side taken
on a freshly booted machine; only the DIMM speed changed:

| DIMM | STREAM read @6thr | samples (tok/s) | decode median |
|---|---|---|---|
| JEDEC 4800 | 63.4 GB/s | 14.8360, 14.8933, 14.9034, 14.9110, 14.9193 | 14.9034 |
| EXPO 6000 | 79.8 GB/s | 15.6083, 15.6137, 15.6288, 15.6411, 15.6620 | **15.6288** |

**+25.9% memory bandwidth → +4.9% throughput.** The measured bandwidth change
matches the nominal DIMM change (+25%), and each series spans under 0.6%.

### Elasticities

| lever | applied | throughput | elasticity | Amdahl-sensitive fraction |
|---|---|---|---|---|
| core clock | +46.8% | +36.4% | 0.78 | **0.84** (bounds 0.79–0.84) |
| DRAM speed | +25.9% | +4.9% | 0.19 | **0.23** (bounds 0.21–0.26) |

Solving `1/(1+y) = (1−f) + f/(1+x)` for each lever, with bounds from pairing the
extreme samples of each side. So **~84% of decode time is core-clock-sensitive and
~23% is DRAM-speed-sensitive** — approximately a partition of decode time, with the
caveat that Amdahl fractions from separate levers need not sum exactly to one.

**A DIMM speed change is not a bandwidth-only change.** It moves bandwidth and
absolute CAS latency together — approximately 16.7 ns at 4800 CL40 versus 12.0 ns
at 6000 CL36. This lever measures DRAM speed as a whole and cannot separate the
two contributions. The 23% is therefore the share sensitive to DRAM generally; if
latency accounts for much of it, the bandwidth-only share is smaller.

### Thread placement — pinned, cooled, `bytes_read` identical throughout

Medians of 3, DDR5-6000, `-n 512`:

| config | cpus | threads | median tok/s |
|---|---|---|---|
| other CCD physical only | `6-11` | 6 | 16.0171 |
| **CCD1 physical only** | `0-5` | 6 | **15.9357** |
| both CCDs physical | `0-11` | 12 | 15.5375 |
| CCD1 physical + SMT | `0-5,12-17` | 6 | 14.4961 |
| all CPUs | `0-23` | 6 | 13.9243 |
| all CPUs | `0-23` | 24 | 12.6664 |
| CCD1 physical + SMT | `0-5,12-17` | 12 | 12.5377 |
| **split across both CCDs** | `0-2,6-8` | 6 | **12.0157** |

**Peak at 6 threads pinned to one CCD's physical cores** — the same peak location as
the bandwidth curve. The two CCDs agree to 0.5% (`0-5` 15.9357, `6-11` 16.0171), so
this is not an artifact of one die. Beyond the peak, added parallelism costs more in
cross-CCD and SMT contention than it gains: 12 threads −2.5%, 24 threads −20.5%.

**Splitting 6 threads across both CCDs costs 16–25% versus keeping them on one**, at
identical thread count and identical work, in 3 of 3 rounds. The engine does not pin
threads.

**More CPUs for the same thread count is worse**, because the scheduler migrates
threads: 6 threads on 6 CPUs 15.9357, on 12 CPUs 14.4961, on 24 CPUs 13.9243.

Published reference for this model: 10.7 tok/s on an M5 Pro.

### Per-token traffic and the ratio

From `waste plan --json` — authoritative, not derived from config arithmetic:

```
trunk_bytes  1035872000   (1.04 GB, re-read in full every token)
state_bytes   110952448
scratch_bytes 186965504
floor_bytes  1376453888
```

Experts: 54853 accesses / 256 tokens = 214.3 per token (nominal routing is 26 MoE
layers × top-8 = 208; the excess is prefill amortisation and read-ahead),
× 2.54 MiB per record ≈ 570 MB. Total **≈ 1.61 GB/token**.

At 14.9034 tok/s (4800): **24.0 GB/s effective against a 63.4 GB/s ceiling = 38%.**
At 15.6288 tok/s (6000): **25.2 GB/s against 79.8 GB/s = 32%.** Raising bandwidth
moves the workload *further* from the ceiling, which is the opposite of what a
bandwidth-bound path does.

### Phase profile

Via the engine's own instrumentation (`WASTE_PROFILE=1 WASTE_LOOKAHEAD=0
WASTE_CACHE_MB=20000`, pinned to `0-5`), the recipe documented in
`docs/TECHNICAL.md`:

| phase | 5 tokens (cold) | 45 tokens (warming) |
|---|---|---|
| LUT build | 8.4% | |
| KDA | 12.0% | |
| MLA | 4.5% | |
| MoE total | 78.6% | |
| — expert I/O | 37.4% | |
| — expert matmul | 38.0% | |
| LUT apply | 29.3% | |
| **`lm_head`** | **4.9%** | **7.3%** |

`lm_head`'s share is cache-state dependent: as the cache warms, expert I/O
shrinks as a fraction and everything else inflates. For reference,
`docs/TECHNICAL.md` reports `lm_head` at **0.2%** for K3, which shares this
model's 163840 vocab but has 93 layers to its 27, so per-layer work dwarfs the
head far more there.

### `lm_head` in isolation — bandwidth-bound

`lm_head.weight` from the manifest: **383,385,600 bytes** per call (fmt 2 = Q8G,
group 128, shape `[163840, 2304]` — 377,487,360 quantised + 5,898,240 scales).

| | |
|---|---|
| median time | **6.600 ms/call** (identical across 3 repeats, 50 steps each) |
| effective | **58.1 GB/s** |
| vs ceiling | **72.8%** of the 79.8 GB/s peak; **75.8%** of the 76.6 low reading |

A single large contiguous matvec **is** bandwidth-bound, at 73–76% of the
achievable streaming ceiling. This is the one place where comparing against
STREAM is apples-to-apples, and where a ≥70%-of-ceiling criterion is meaningful.

Both statements hold at once: `lm_head` is bandwidth-bound, and `lm_head` is
0.2–7.3% of the decode step depending on model and cache state. The aggregate
forward pass sits at 32% of ceiling with a 23% DRAM-sensitive share.

## Interpretation

Three independent measurements agree:

- **Core clock: ~84% of the time budget** (bounds 0.79–0.84). +46.8% in-load clock
  buys +36.4%.
- **DRAM speed: 23%** (bounds 0.21–0.26). +25.9% bandwidth buys +4.9%.
- **Parallelism: nothing beyond one CCD's physical cores.** 12 threads −2.5%, 24
  threads −20.5%.

So decode time approximately partitions into a **core-clock-scaled ~84%** and a
**DRAM-speed-scaled ~23%**, with the disk at ~5% inside them. The clock-scaled bulk
is not SIMD arithmetic: per the profile it sits in the LUT path, whose cost
`src/model.c`'s own analysis pins on the dependent load→address→load gather chains —
cache-hit latency counted in core cycles. That is also what `docs/BACKENDS.md`
describes:

> This engine issues several hundred small dependent matvecs per token and
> waits for each.

For the CUDA question the corrected finding cuts the other way from the one it
replaces. The dominant bucket is latency-bound dependent gathers, which wider
vectors do not touch but massive thread-level parallelism hides — and the measured
GPU result on exactly that bucket (2.2× on the VQ3R expert path, below) is
consistent. What still decides gate 2 is not the kernel but the transfer term and
the VRAM fit. The argument rests on measured elasticities rather than on analogy to
the Metal result, which Apple's unified memory had made unavailable.

The ratio against the streaming ceiling corroborates it from the opposite
direction — it gets *worse* as bandwidth improves:

| | ceiling @6thr | decode | effective | ratio |
|---|---|---|---|---|
| DDR5-4800 | 63.4 GB/s | 14.9034 tok/s | 24.0 GB/s | 38% |
| DDR5-6000 | 79.8 GB/s | 15.6288 tok/s | 25.2 GB/s | **32%** |

Were bandwidth the binding constraint, raising it would pull the workload toward
the ceiling. Instead the workload fell further behind, because throughput moved
4.9% while the ceiling moved 25.9%.

### Limits of this conclusion

**38% of STREAM is an upper bound on available headroom, not a measure of
efficiency.** STREAM is a dependency-free sequential stream; a chain of dependent
matvecs cannot reach it by construction.

This is also why a ≥70%-of-ceiling criterion is sound for an isolated `lm_head` —
that genuinely is one large contiguous stream, making the comparison
apples-to-apples — and does not transfer to the aggregate forward pass.

**`tools/memplan.py` agrees with `waste plan` to within 8% on this model**
(predicted 1.01 GB trunk / 1.18 GB floor; actual 988 MB / 1.28 GB). K3 shows a
1.67× gap between the two; the cause is unestablished, plausibly the MoonViT
vision tower, which memplan does not model.

## Gate 2 — what one dependent matvec costs on a discrete GPU

RTX 5060 Ti, sm_120, 36 SMs, 15.5 GB, 448 GB/s theoretical, **PCIe Gen5 x8
confirmed under load**. Built and run via `gate2_pcie.cu` inside a CUDA 12.8
container — the container uses the host driver and only the runtime lives in the
image, verified by the calibration below. Correctness checked against a CPU
reference at rel L2 1.02e-07 before any timing.

### Dispatch floor

| | |
|---|---|
| empty kernel, launch + synchronize | **4.39 µs** |
| empty kernel, launch only (amortised) | 1.30 µs |

Single-digit microseconds is native-normal, which is also the container
calibration: a result in the tens would have meant the environment was adding a
layer and every launch-sensitive number below would be unsafe.

### Two shapes

| | `lm_head` [163840×2304] 383 MB | expert matrix [1024×2304] 2.4 MB |
|---|---|---|
| kernel only | 1.0124 ms → **378.7 GB/s** | 0.0059 ms → **404.3 GB/s** |
| full round trip | 1.0555 ms (+43 µs) | 0.0194 ms (+13.5 µs) |
| dependent chain | 1.0152 ms/dispatch | 0.0114 ms/dispatch |
| queued chain | 1.0048 ms/dispatch | 0.0059 ms/dispatch |
| dependency cost | 10.4 µs | 5.5 µs |

The GPU reaches 85–90% of its theoretical VRAM bandwidth. Against the CPU's
measured 6.600 ms on the same `lm_head`, **the GPU round trip is 6.25× faster.**

Dispatch overhead is not the obstacle for a restructured engine: one dispatch per
layer is 27 × 4.39 µs = **0.1 ms/token**. It only binds the naive
backend-shim shape, at 624 × 11.4 µs = 7.13 ms/token.

### The term that decides it

| | |
|---|---|
| H2D, pinned, 544 MiB = 570 MB (one token's routed experts) | **19.809 ms → 28.8 GB/s** |
| H2D, pageable | 21.016 ms → 27.1 GB/s |
| as a share of a measured 62.7 ms CPU token | **31.6%** |
| expert set vs usable VRAM | 16.5 GB vs 15.5 GB — **does not fit** |

28.8 GB/s is 90% of Gen5 x8 theoretical, so the link is performing correctly.
**It is also slower than this CPU's own RAM at 63–80 GB/s.** For the expert
stream the GPU is structurally on a worse path to the same data: it must read
experts from host RAM and then push them across a link running at half that
speed.

Projecting a perfect on-device engine (residual resident, one dispatch per layer)
from these measured parts — a projection, not a measurement:

| term | ms/token |
|---|---|
| expert H2D | **19.8** |
| trunk read at 379 GB/s | 2.7 |
| expert decode + matvec, **measured** | **13.9** |
| dispatch, 27 × 4.39 µs | 0.1 |
| `lm_head` | 1.0 |
| total | **~37.5 → ~27 tok/s** |

Against the measured 62.7 ms / ~16 tok/s CPU baseline that is **~1.7×**, with 53%
of it in transfer.

The expert term is measured rather than substituted, and that changed the answer. An
earlier version of this table used 3.7 ms from `matvec_q8g`, an int8 kernel — but
experts are residual VQ and must be decoded every token, since 16.53 GiB of 3-bit
experts is ~88 GB at f16. `gate2_vqdecode.cu` implements the real operation both ways:

| per token, 26 layers × top-8, kernels only | decode-matvec | LUT, engine amortization |
|---|---|---|
| **VQ3R** (stages=3) | **13.86 ms** | 15.85 ms |
| VQ2R (stages=2) | 12.48 ms | **9.70 ms** |

Correct to 3e-07 rel L2 against a CPU reference. LUT apply scales with stages
(+66% per expert for +50% lookups); decode-matvec is nearly flat (+11%) because its
M×N MAC term is stages-independent, so **the algorithms cross between 2 and 3 stages**.
On a 256-entry container a GPU prefers to reconstruct the weights — the opposite of
the CPU's choice. The LUT saves FLOPs at the cost of a table that cannot leave L2
(864 KB at three stages); the codebook is 24 KiB and lives in shared memory. On a GPU,
FLOPs are free and gathers are not.

**Scope:** a 256-entry result. `WQ_VQ4P` (§41) spends the same 24 bits as four 6-bit
indices into 64-entry tables, shrinking the LUT to 288 KB fp32 / **72 KB int8** — and
72 KB fits shared memory, which is the only reason reconstruction won here. The
crossover is a property of the codebook shape, not the device. Not measured: needs a
64-entry path, a fresh conversion and 0.6.4.

Against the CPU's expert-matmul time — the profiler's share (48.7% VQ3R, 52.9% VQ2R)
applied to the 62.7 / 67.9 ms bench medians; profile and bench run different
read-ahead settings, so the share is approximate — the GPU is **2.2×** and **3.7×**. Well short of the 6.25×
the contiguous `lm_head` matvec achieves, which is the point: this workload's shape,
not the device, is what limits it.

### The configuration that would invert this — built and measured

The expert set misses VRAM by 1 GB. If it fit, the PCIe hop would become a one-time
load and the per-token transfer would disappear. `convert.py --stages 2` was run,
everything else default, and the result measured against the VQ3R container.

| | VQ3R | VQ2R |
|---|---|---|
| expert bank | 16.53 GiB | 11.04 GiB |
| per expert record | 2.543 MiB | 1.699 MiB |
| resident (trunk + state + scratch) | 1.24 GiB | 1.21 GiB |
| total on device | 17.77 GiB | **12.25 GiB** |
| fits 15.5 GiB usable VRAM | no, by 2.27 GiB | **yes, by 3.25 GiB** |
| median tok/s on CPU (22G, `0-5`, 6 thr, `-n 512`) | **15.9601** | 14.7337 |
| reconstruction error, median of 312 tensors | 19.51% | **33.19%** |

Bank ratio 0.6682 against a bits-per-weight ratio of 0.6667 — per-row f16 scales and
index-block padding do not scale with stages.

**It fits, and it is slower on the CPU: −7.7%, despite 32% smaller records.** A
record-scaled budget (15.78 G, holding cache capacity constant in *records* rather
than bytes) gives 14.6873, within 0.3%, so this is the format and not the cache. The
profile shows the trade — expert I/O 0.69 → 0.54 s (−22%), while expert mm, which is
almost entirely the LUT path (build + apply sum to 2.19 of its 2.22 s), rises 2.22 →
2.47 s (+11%). The profile runs read-ahead off, so it shows the direction of the
trade rather than the full −7.7%.

The cause is an implementation artifact, not the format: `vq_rows` has an
`if (st == 3)` fast path and `st == 2` falls through to the generic one-row-at-a-time
loop, so VQ2R issues 33% fewer lookups and still loses. Measured on 0.6.3 — §41 has
since reworked this path around a 64-entry table.

**The quality cost closes the loophole.** 33.19% reconstruction error reproduces the
project's own Gate 3 finding — `docs/GATES.md`: 19.4% at 3 bits, "2-bit VQ stays
unsafe at 33%" — measured here independently at 19.51% and 33.19%.
`verify_container.py` reports FAIL for the same reason: its threshold is 0.30, the
Gate 3 operating point. The parse is clean.

So the shape that fits VRAM is the one Gate 3 rules out, and the shape that passes
Gate 3 misses VRAM by 2.27 GiB. **The gate-2 conclusion holds for every configuration
at the project's own quality bar.**

## Gate 3 — can the expert stream reach VRAM without a host bounce?

`gdscheck -p` from `gds-tools-13-1`, GDS release 1.16.1.26:

```
NVMe               : compat          (all transports: compat)
properties.use_compat_mode : true
block.nvme.use_pci_p2pdma  : false
GPU index 0 NVIDIA GeForce RTX 5060 Ti bar:1 bar size (MiB):16384 supports GDS
Nvidia Driver Info Status: Supported(Nvidia Open Driver Installed)
Platform verification succeeded
WARN: GDS is not guaranteed to work functionally or in a performant way with iommu=on/pt
```

**Compatibility mode on every transport**, so reads go disk → host RAM →
`cudaMemcpy`. The hop is not avoided.

Three things make this settled rather than provisional:

- **Not a silicon limitation.** The card reports `supports GDS` with BAR1 at the
  full 16384 MiB, and platform verification succeeds. The blocker is that
  `nvidia_fs` (minimum 2.12) is absent — `modinfo nvidia_fs` reports the module
  does not exist.
- **Obtaining it is hostile on this class of system.** `nvidia-fs-dkms` exists,
  but pulls `nvidia-dkms-590-open` (595.84) alongside a prebuilt
  `nvidia-driver-595-open` (595.71.05) — two sources for `nvidia.ko` at
  different versions. Prebuilt `linux-modules-nvidia-fs-*` exist only for
  `-nvidia` flavour kernels, not `-generic`. And GDS is not guaranteed with
  `iommu=on/pt`, which this system requires for VFIO passthrough.
- **Amdahl-bounded regardless.** The engine serves **98.1%** of expert reads from
  its RAM cache, so GDS could only affect the ~2% that miss — and on a miss the
  disk is the slow link (3.4 GB/s here) rather than the bounce. GDS removes a
  memcpy; it does not raise a ceiling.

The "~53% of a K3 decode step is expert reads" regime is cold-cache and
K3-scale, where the expert set cannot fit in RAM. That is where GDS could matter,
and it is also the regime a 16 GB consumer card cannot serve.

## Reproducing

```sh
sudo cpupower frequency-set -g performance
./env_snapshot.sh results/env.txt
cc -O2 -fopenmp -march=native -o bw_stream bw_stream.c
for n in 1 2 4 6 8 12 16 24; do OMP_NUM_THREADS=$n OMP_PROC_BIND=spread OMP_PLACES=cores ./bw_stream; done
./gate1_bench.sh -n 512 -r 3                      # placement matrix
./gate1_levers.sh clock                            # compute elasticity
REPS=5 DIMM_MTS=6000 ./gate1_levers.sh bandwidth   # DRAM elasticity, one side
WASTE_PROFILE=1 WASTE_LOOKAHEAD=0 WASTE_CACHE_MB=20000 \
  taskset -c 0-5 ../waste/test_forward $CONTAINER 1008,10484,318,15383,387 /tmp/p.bin 45
```

For the DRAM lever, run the second side after changing **only** the DIMM speed,
on a freshly booted machine, and re-measure the ceiling — the old denominator does
not carry over. Repeat the peak thread count a few times; a single reading can be
10% low. Then derive the elasticity from both sides at once, which keeps the
Amdahl fraction generated rather than hand-computed:

```sh
./mkreport.sh <4800-results-dir> <6000-results-dir>
```

For gate 2, no host CUDA install is required if a CUDA ≥12.8 image is available
(12.8 is the release that added Blackwell sm_120):

```sh
docker run --rm --gpus all --user "$(id -u):$(id -g)" --cpuset-cpus 0-5 \
  -v "$PWD:/w" -w /w <cuda-image> \
  bash -c 'nvcc -O3 -arch=sm_120 -o gate2_pcie gate2_pcie.cu && ./gate2_pcie'
```

`--cpuset-cpus` should match the CCD used for the CPU measurements so host-side
timings are comparable.

## Not measured here

- **Bandwidth and DRAM latency separately.** A DIMM speed change moves both. An
  isolated split would need fixed-frequency timing changes.
- **GDS in GDS mode.** Reaching it requires `nvidia-fs`, whose install conflicts
  with the driver packaging on this system, and it is not guaranteed with
  `iommu=on/pt`, which this system needs. Measured in compatibility mode only.
- **GPU throughput on a VQ residual decode.** On-device experts must stay compressed
  (16.53 GiB at 3 bits is ~88 GB at f16), so a CUDA backend would decode every token.
  The 405 GB/s expert figure is `matvec_q8g`, an int8 kernel, and does not cover it.
  Only relevant if the bit allocation changes, since VQ2R is below the Gate 3 bar.
- **VQ2R quality on a real eval.** Reconstruction error and single-prompt logit
  divergence are proxies; a perplexity harness needs a dataset this package lacks.
- **Gate 4** — one dispatch per layer with the residual resident. That is the
  "different engine", not a backend.
- **Contexts beyond 4096**, and prefill as distinct from decode.

## Added after the issue #11 package

Gates 1–3 are the scripts listed above. These came later; their results sit in the
same `results/` tree.

| file | purpose |
|---|---|
| `xpar_placement.sh` | `WASTE_XPAR` against CCD placement, round-major — whether one-task-per-expert changes the placement penalty |
| `cpus_vs_taskset.sh` | in-process `--cpus` against whole-process `taskset`, same two cpusets, one session |
| `k2_threads_sweep.sh` | thread count, CCD placement and `WASTE_XPAR` on a 1T DeepSeek-V3 container |
| `model_name_audit.py` | diffs a checkpoint's tensor names against the names `src/model.c` looks up, before a conversion runs |
| `test_fp8_blocks.py` | fp8 block-scale dequant, synthetic cases and a bit-exact cross-check against a real checkpoint |

## Running these from inside a checkout

Every script defaults `WASTE` to `../waste/waste`, correct where they were written —
a sibling directory to the engine checkout — and wrong from inside one. They are
published exactly as they ran, so that each log corresponds to the script above it;
set the path rather than editing them:

```sh
WASTE=/path/to/waste CONTAINER=/path/to/model.waste ./gate1_levers.sh clockside
```

`CONTAINER`, `BUDGET`, `NTOK`, `CPUS`, `THREADS`, `COOLDOWN` and `REPS` override the
same way.

## What would have to change for any of this to live upstream

None of it is portable as written. The couplings are worth naming rather than
leaving to be discovered:

- **The CPU lists are this machine's topology.** `0-5`, `0-5,12-17`, `0-2,6-8` and
  `0-11` are Zen 5 dual-CCD sets, read from `cache/index3/shared_cpu_list`. On any
  other part they name the wrong cores, and the scripts do not derive them.
- **The clock lever is `amd_pstate`-specific.** It caps `scaling_max_freq` and
  verifies the cap in-load, because on `amd_pstate` in active mode the governor does
  not move the clock at all. `intel_pstate` has different semantics, and the same
  script would measure nothing there.
- **Container and model paths are absolute to this machine.**
- **Two `sudo` calls** — `dmidecode -t 17` for DIMM speed, `cpupower` for the
  governor — both degrading to a warning rather than failing.
- **`cpus_vs_taskset.sh` has a known bug.** It completes every run and writes them
  all to the log, then its median section fails under `set -u` because an
  associative-array key contains spaces. The raw rows are intact; recompute the
  medians from them.
