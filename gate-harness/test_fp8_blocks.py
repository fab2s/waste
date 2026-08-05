#!/usr/bin/env python3
# test_fp8_blocks.py — the fp8 block-scale patch, tested without downloading anything.
#
# The patch adds F8_E4M3/F8_E5M2 to the converter's two safetensors readers and applies
# the per-tile `_scale_inv` companions that fp8 checkpoints carry (K2, DeepSeek V3/R1).
# It has one property that makes a test mandatory rather than nice: getting the tile
# mapping wrong produces plausible garbage. Shapes still agree, values are still finite
# and weight-shaped, and nothing downstream notices.
#
# The case that caught a real bug during development: the block size must come from the
# checkpoint's config, NOT be inferred from the weight/scale shape ratio. 300 rows with
# 3 scale rows admits both 128 (the truth, partial last tile) and 100 (a clean split),
# and the shape check passes for both, so the scales land on the wrong rows silently.
#
# What cannot be tested, and is documented rather than asserted: a
# compatible-but-wrong block size. [100,128] on a 300x260 tensor whose scale is (3,3)
# is accepted because ceil(300/100) is also 3. Only a gross mismatch is catchable. The
# protection is that the value comes from the authoritative source.
#
#   ./test_fp8_blocks.py                       # synthetic only, no model needed
#   ./test_fp8_blocks.py --real /data/atlas/ai/models/kimi-k2
#
# SPDX-License-Identifier: Apache-2.0
import argparse
import json
import os
import struct
import sys
import tempfile

import torch

WASTE_TOOLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "waste", "tools")
sys.path.insert(0, WASTE_TOOLS)

FAIL = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}{'  ' + detail if detail else ''}")
    if not ok:
        FAIL.append(label)


def write_st(path, tensors):
    hdr, blob, off = {}, bytearray(), 0
    for k, t in tensors.items():
        t = t.contiguous()
        raw = ((t.view(torch.uint8) if t.dtype == torch.float8_e4m3fn else t)
               .numpy().tobytes())
        dt = {torch.float8_e4m3fn: "F8_E4M3", torch.float32: "F32"}[t.dtype]
        hdr[k] = {"dtype": dt, "shape": list(t.shape),
                  "data_offsets": [off, off + len(raw)]}
        blob += raw
        off += len(raw)
    hj = json.dumps(hdr).encode()
    open(path, "wb").write(struct.pack("<Q", len(hj)) + hj + bytes(blob))


def quantize(W, B=128):
    """Produce fp8 + per-tile scales the way a real checkpoint does: scale each tile so
    its largest element lands on e4m3's 448, divide, cast."""
    M, N = W.shape
    sm, sn = -(-M // B), -(-N // B)
    scale = torch.zeros(sm, sn)
    q = torch.zeros_like(W)
    for i in range(sm):
        for j in range(sn):
            tile = W[i * B:(i + 1) * B, j * B:(j + 1) * B]
            s = tile.abs().max() / 448.0
            scale[i, j] = s
            q[i * B:(i + 1) * B, j * B:(j + 1) * B] = tile / s
    return q.to(torch.float8_e4m3fn), scale


def synthetic(d):
    import convert
    torch.manual_seed(0)

    def build(M, N, block=(128, 128), with_scale=True):
        W = torch.randn(M, N) * 3.0
        q, sc = quantize(W)
        t = {"a.weight": q} | ({"a.weight_scale_inv": sc} if with_scale else {})
        write_st(f"{d}/m.safetensors", t)
        json.dump({"weight_map": {k: "m.safetensors" for k in t}},
                  open(f"{d}/model.safetensors.index.json", "w"))
        json.dump({"quantization_config": {"quant_method": "fp8", "fmt": "e4m3",
                                          "weight_block_size": list(block)}},
                  open(f"{d}/config.json", "w"))
        return W

    print("synthetic:")
    for (M, N, label) in [(256, 256, "aligned tiles"),
                          (300, 260, "partial tiles on both axes")]:
        W = build(M, N)
        got = convert.ShardReader(d).get("a.weight")
        rel = ((got - W).norm() / W.norm()).item()
        check(f"{label} {M}x{N}", rel < 0.05, f"rel L2 {100*rel:.3f}% (e4m3 floor ~2.6%)")

    build(300, 260, with_scale=False)
    try:
        convert.ShardReader(d).get("a.weight")
        check("fp8 without _scale_inv refuses", False, "returned a tensor")
    except KeyError:
        check("fp8 without _scale_inv refuses", True)

    build(300, 260, block=(64, 64))
    try:
        convert.ShardReader(d).get("a.weight")
        check("gross block mismatch refuses", False, "silently accepted")
    except ValueError:
        check("gross block mismatch refuses", True, "[64,64] wants (5,5), scale is (3,3)")

    build(300, 260, block=(100, 128))
    try:
        convert.ShardReader(d).get("a.weight")
        check("compatible-but-wrong block accepted (documented limit)", True,
              "[100,128] undetectable by shape — hence config, not inference")
    except ValueError:
        check("compatible-but-wrong block accepted (documented limit)", False,
              "unexpectedly refused; the docstring's claim needs updating")


def real(model_dir):
    """Cross-check one real tensor against an index-array dequant (different code path)."""
    import convert
    idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
    name = next((k for k in idx if k.endswith(".weight") and k + "_scale_inv" in idx
                 and idx[k] == idx[k + "_scale_inv"]), None)
    print(f"\nreal checkpoint: {model_dir}")
    if not name:
        check("a weight and its scale in one shard", False, "none found")
        return
    r = convert.ShardReader(model_dir)
    W = r.get(name)
    shard = os.path.join(model_dir, idx[name])
    with open(shard, "rb") as fh:
        (n,) = struct.unpack("<Q", fh.read(8))
        hdr = json.loads(fh.read(n))
        base = 8 + n

        def rd(nm, dt):
            b, e = hdr[nm]["data_offsets"]
            fh.seek(base + b)
            return torch.frombuffer(bytearray(fh.read(e - b)), dtype=dt).view(*hdr[nm]["shape"])
        qf = rd(name, torch.float8_e4m3fn).float()
        sc = rd(name + "_scale_inv", torch.float32)
    bm, bn = r.fp8_block
    M, N = qf.shape
    ri = (torch.arange(M) // bm).unsqueeze(1).expand(M, N)
    ci = (torch.arange(N) // bn).unsqueeze(0).expand(M, N)
    check(f"{name} bit-exact vs index-array dequant", torch.equal(W, expect := qf * sc[ri, ci]),
          f"max diff {(W-expect).abs().max().item():.3e}, block {r.fp8_block}")
    check("values are weight-shaped", bool(torch.isfinite(W).all()) and W.abs().max() < 100,
          f"absmax {W.abs().max():.4f}, mean|W| {W.abs().mean():.6f}")
    check("raw fp8 saturates e4m3", abs(qf.abs().max().item() - 448.0) < 1.0,
          f"absmax {qf.abs().max().item():.1f} — confirms per-tile max/448 scaling")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", help="an fp8 HF checkpoint dir to cross-check against")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as d:
        synthetic(d)
    if args.real:
        real(args.real)
    print()
    if FAIL:
        print(f"{len(FAIL)} FAILED: {', '.join(FAIL)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
