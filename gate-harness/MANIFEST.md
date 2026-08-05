# Which log backs which published number

Every figure quoted in [#11](https://github.com/sqliteai/waste/issues/11),
[#23](https://github.com/sqliteai/waste/issues/23) and
[#22](https://github.com/sqliteai/waste/pull/22), with the file it came from and a
string to grep for. Anything not listed here is context, not evidence.

## Gate 1 — is the x86 CPU path bandwidth-bound?

| claim | value | file | grep |
|---|---|---|---|
| memory ceiling, JEDEC 4800 | 63.4 GB/s @6 thr | `results/dimm4800_20260804_132202/bw_stream.log` | `63.4` |
| memory ceiling, EXPO 6000 | 79.8 GB/s @6 thr | `results/dimm6000_20260804_134154/bw_stream.log` | `79.` |
| ceiling is a max over repeats, not one scan | 76.6–79.8 | `results/dimm6000_20260804_134154/bw_stream_repeat.log` | `threads` |
| clock lever, capped side | 3629 MHz → 11.7297 tok/s | `results/lever_clockside_20260804_173438.log` | `MEDIAN` |
| clock lever, uncapped side | 5327 MHz → 15.9939 tok/s | `results/lever_clockside_20260804_174127.log` | `MEDIAN` |
| **the governor is not a clock lever** | powersave 5332 MHz → 15.6050 | `results/lever_clockside_20260804_172313.log` | `in-load` |
| DRAM lever, 4800 side | 14.9034 tok/s median | `results/dimm4800_20260804_132202/dram_lever.log` | `MEDIAN` |
| DRAM lever, 6000 side | 15.6288 tok/s median | `results/dimm6000_20260804_134154/dram_lever.log` | `MEDIAN` |
| `f_clock` 0.84 (0.79–0.84), `f_dram` 0.23 (0.21–0.26) | derived | `results/dimm6000_20260804_134154/REPORT.md` | `elasticity` |
| cross-CCD placement penalty | raw tok/s rows; the % is derived | `results/pinned_ccd_matrix.log` | `cpus` |
| 6 threads given 12 or 24 CPUs costs 9–13% | | `results/control_cpus_vs_threads.log` | `threads` |
| hit rate rises with run length, 94.0 → 98.1% | | `results/cache_hit_vs_length.log` | `hit` |
| `WASTE_PROFILE` phase shares, 4.9% / 7.3% | | `results/phase_profile.log` | `%` |
| `WASTE_XPAR` against CCD placement | | `results/xpar_placement_20260804_192132.log` | `xpar` |

`bytes_read 15244357632` appears on every accepted gate-1 throughput row. A run
whose `bytes_read` differed was rejected rather than reported.

## Gate 2 — PCIe and the GPU

| claim | value | file | grep |
|---|---|---|---|
| dispatch floor | 4.39 µs launch+sync | `results/clean_20260804_110412/gate2_pcie.log` | `4.39` |
| `lm_head` kernel | 385.7 GB/s | same | `lm_head` |
| one expert matrix | 405.3 GB/s | same | `405` |
| full round trip vs 6.600 ms CPU | 1.0561 ms | same | `round` |
| **the deciding row** — H2D, 544 MiB of routed experts | 19.807 ms → 28.8 GB/s | same | `28.8` |
| `lm_head` isolated, 73–76% of ceiling | | `results/lm_head_isolated.log` | `GB/s` |
| VQ decode vs LUT, VQ3R | 13.86 vs 15.85 ms/token | `results/vqdecode_20260804_145704/vqdecode.log` | `13.86` |
| VQ decode vs LUT, VQ2R (inverts) | 12.48 vs 9.70 ms/token | same | `9.70` |
| record geometry the kernel ran on | | `results/vqdecode_20260804_145704/meta_vq3r.json`, `meta_vq2r.json` | |

## Gate 3 — GPUDirect Storage

| claim | file |
|---|---|
| `gdscheck -p` output, consumer GeForce gets compatibility mode | `results/clean_20260804_110412/gdscheck.log` |
| `nvidia-fs` availability on this host | `results/gate3_nvidia_fs_availability.log`, `results/clean_20260804_110412/nvidia_fs_availability.log` |

## VQ2R — the container that would have inverted gate 2

| claim | value | file | grep |
|---|---|---|---|
| VQ3R reconstruction error | median 19.51% | `results/quant_20260804_142155/verify_kimi-linear-48b.log` | `19.51` |
| VQ2R reconstruction error | median 33.19% | `results/quant_20260804_142155/verify_kimi-linear-48b-vq2r.log` | `33.19` |
| top-1 agrees, KL 0.0179 | | `results/quant_20260804_142155/quant_compare.log` | `KL` |
| expert bank, and whether it fits 15.5 GiB VRAM | 16.53 GiB NO (−2.27) vs 11.04 GiB YES (+3.25) | `results/quant_20260804_142155/quant_compare.log` | `fits in` |
| VQ2R is 7.7% slower on the CPU | | same | `tok/s` |
| the conversion itself | | `results/convert_vq2r_20260804_141013.log` | |

## Thread placement (#23)

| claim | value | file |
|---|---|---|
| `taskset` 1 CCD → split | 15.4846 → 11.9989, −22.5% | `results/cpus_vs_taskset_20260805_224649.log` |
| `--cpus` 1 CCD → split | 15.2762 → 12.0600, −21.1% | same |

Twelve accepted runs, `bytes_read 15244357632` throughout. The log's own median
section fails under `set -u` on an associative-array key containing spaces; the
per-run rows above it are intact and the medians were recomputed from them.

## diskbench (#22)

| claim | file |
|---|---|
| 970 PRO before the fix — 44.67 / 65.72 GB/s over a 3.94 GB/s link | `results/diskbench/970pro_before.log` |
| 970 PRO with `O_DIRECT` — 3.15 / 3.33 GB/s | `results/diskbench/970pro_odirect.log` |
| 9100 PRO, Gen5 x4 | `results/diskbench/9100pro_gen5.log` |

## Environment

`env_snapshot.sh` output, one pair per lever side:
`results/clean_20260804_110412/env_pre.txt` and `env_post.txt`, plus
`env_pre.txt` in each `dimm*` directory. Each records CPU, governor, `scaling_max_freq`, DIMM speed,
kernel, container and free memory.

The `quant`, `vqdecode` and `diskbench` directories carry their tools' own output
and no environment snapshot.

## Not included

Every file in `results/` is cited above; nothing is carried as context. Left out:
the raw per-run inputs the comparisons were computed from (logit dumps, `plan`
JSON, `bench` JSONL, per-container profiles) — the derived tables are in
`quant_compare.log` and the `verify` logs, and the inputs are only usable against
the same two containers. An earlier unpinned thread scan and an earlier
`gate2_pcie` pass, both superseded before anything was published. A Kimi-K2 thread
sweep, whose figures are held back pending a correctness fix to that container's
attention path.
