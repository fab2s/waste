# gate_quant  2026-08-04T14:21:55+02:00
# A=/home/fab2s/ai/waste_containers/kimi-linear-48b.waste
# B=/home/fab2s/ai/waste_containers/kimi-linear-48b-vq2r.waste
# WASTE 0.6.3 (container v0, backend AVX-512, crc32 slice8, x86_64)

## Footprint

| | kimi-linear-48b | kimi-linear-48b-vq2r |
|---|---|---|
| expert format | VQ3R | VQ2R |
| residual stages | 3 | 2 |
| bits per weight | 3 | 2 |
| expert bank | 16.53 GiB | 11.04 GiB |
| per expert record | 2.543 MiB | 1.699 MiB |
| resident (trunk+state+scratch) | 1.24 GiB | 1.21 GiB |
| total on device | 17.77 GiB | 12.25 GiB |
| fits in 15.5 GiB VRAM | **NO** (-2.27 GiB) | **YES** (+3.25 GiB) |

Bank ratio 0.6682 against a bits-per-weight ratio of 0.6667 — the difference is the per-row f16 scales and index-block padding, which do not scale with stages.

## Reconstruction error vs source weights

- **kimi-linear-48b**: mean 19.55%, max 22.08% over 312 tensors
  round-trip: PASS
- **kimi-linear-48b-vq2r**: mean 33.27%, max 37.63% over 312 tensors
  round-trip: see log

## Logit fidelity on a fixed prompt

Prompt ids `1008,10484,318,15383,387`, greedy, same pinning.

| metric | value |
|---|---|
| vocab | 163840 |
| top-1 kimi-linear-48b / kimi-linear-48b-vq2r | 17374 / 17374 — AGREE |
| top-1 probability | 0.9284 / 0.9479 |
| top-10 overlap | 7/10 |
| KL(kimi-linear-48b||kimi-linear-48b-vq2r) | 0.0179 nats |
| KL(kimi-linear-48b-vq2r||kimi-linear-48b) | 0.0139 nats |
| rel L2 of logits | 9.4217% |

Greedy continuations (first divergence is what matters):
```
kimi-linear-48b                    13 646 10484 318 19509 387 31082 13 646 10484 318 16458 387 28202 13 646 
kimi-linear-48b-vq2r               13 17374 387 276 10604 5243 306 15383 316 387 5624 395 1682 10313 11 6013 
```

## Throughput

Equal budget `22G`; record-scaled budget for VQ2R is 15784499624 bytes.

| container | budget | median tok/s | hit rate | bytes_read | disk GB/token |
|---|---|---|---|---|---|
| kimi-linear-48b | 22G | **15.9601** | 96.52% | 15244357632 | 0.030 |
| kimi-linear-48b-vq2r | 22G | **14.7337** | 96.37% | 10344898560 | 0.020 |
| kimi-linear-48b-vq2r-scaled | 15784499624 | **14.6873** | 96.37% | 10344898560 | 0.020 |

`bytes_read` is disk traffic, not memory traffic: at a high hit rate most per-token
bytes are re-reads from the RAM cache and never touch the drive.

## Phase profile (WASTE_PROFILE=1, 50 steps, cpus 0-5)

| phase | VQ3R | VQ2R |
|---|---|---|
| LUT build | 0.50   10.9% | 0.47   10.0% |
| kda | 0.77   16.9% | 0.77   16.6% |
| mla | 0.33    7.1% | 0.33    7.0% |
| moe(all) | 3.13   68.7% | 3.23   69.2% |
| expert I/O | 0.69   15.1% | 0.54   11.5% |
| expert mm | 2.22   48.7% | 2.47   52.9% |
| lm_head | 0.33    7.3% | 0.33    7.2% |
| LUT apply | 1.69   37.2% | 1.98   42.4% |
| accounted | 4.55 | 4.66 |

---
Raw logs: `results/quant_20260804_142155/`
