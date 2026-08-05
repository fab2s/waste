#!/usr/bin/env python3
# extract_expert.py — dump one expert record's raw VQ payload, its codebooks, and a
# CPU reference result, so a CUDA program can be checked against the engine's own
# semantics without linking the engine.
#
# Why a separate extractor: the container's record layout is not a flat array. Indices
# are stored blocked as [M/64][N/8][64][stages] (index_block 64, which VQ_TILE must
# equal), and the per-row f16 scales live at chan_corr_off, after the three index
# arrays. Getting that wrong produces a kernel that runs fast and computes nonsense,
# which is the failure mode worth engineering against. The parsing here mirrors
# tools/verify_container.py, which is checked against the source weights.
#
# Emits into <outdir>:
#   meta.json        shapes, stages, entries, vec_dim, block
#   codebooks.f32    [3 kinds][stages][256][8] float32, in kind-major order
#   idx_<kind>.u8    raw index bytes, exactly as stored (still blocked)
#   scale_<kind>.f16 per-output-row f16 scales
#   x_<kind>.f32     the input activation vector for that kind's matvec
#   ref_<kind>.f32   reference y = W x, computed from the dequantized matrix
#
# gate and up take the layer input (length N = hidden/latent); down takes the
# intermediate (length N = inter). Reference vectors are deterministic given --seed so
# the CUDA side can regenerate nothing and simply compare.
#
#   ./extract_expert.py --container ~/ai/waste_containers/kimi-linear-48b-vq2r.waste \
#       --layer 1 --expert 0 --out /tmp/vqref
#
# SPDX-License-Identifier: Apache-2.0
import argparse
import json
import os
import struct
import sys

import numpy as np

MAGIC_EXPERT = 0x50584557
MAGIC_CODEBOOK = 0x4B424357
ALIGN = 4096
HDR = "<IHHBBHHHIIIIIIII"
HDR_SIZE = 48
KINDS = ("gate", "up", "down")


def load_codebooks(path, entries, vec_dim):
    books, data = [], open(path, "rb").read()
    rec = 16 + entries * vec_dim * 2
    for off in range(0, len(data), rec):
        magic, _cid, _fmt, vdim, n, _r = struct.unpack("<IHBBII", data[off:off + 16])
        if magic != MAGIC_CODEBOOK:
            sys.exit(f"bad codebook magic at {off:#x}")
        if vdim != vec_dim or n != entries:
            sys.exit(f"codebook {off:#x}: vdim {vdim} n {n}")
        books.append(np.frombuffer(data[off + 16:off + rec],
                                   dtype=np.float16).reshape(n, vdim).astype(np.float32))
    return books


def unblock(raw, M, N, stages, vec_dim, block):
    """Stored [M/block][N/8][block][stages] -> [nvec][stages] in row-major vector order."""
    nvr = N // vec_dim
    if not block:
        return raw.reshape(-1, stages)
    nb = (M + block - 1) // block
    t = raw.reshape(nb, nvr, block, stages).transpose(0, 2, 1, 3)
    return t.reshape(nb * block, nvr, stages)[:M].reshape(-1, stages)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--container", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--expert", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    man = json.load(open(os.path.join(args.container, "manifest.json")))
    q = man["expert_quant"]
    stages, entries, vec_dim = q["stages"], q["entries"], q["vec_dim"]
    block = q.get("index_block", 0)
    cfg = man["config"]
    hid = cfg.get("hidden_size")
    inter = (cfg.get("moe_intermediate_size")
             or cfg.get("intermediate_size_moe")
             or cfg.get("intermediate_size"))
    lat = cfg.get("latent_dim") or hid
    shapes = {"gate": (inter, lat), "up": (inter, lat), "down": (lat, inter)}

    meta = man["layers"][str(args.layer)]
    bank = open(os.path.join(args.container, meta["file"]), "rb").read()

    # Records are 4 KiB-aligned and variable-length; walk to the requested expert.
    off, eid = 0, None
    for _ in range(meta["experts"]):
        h = struct.unpack(HDR, bank[off:off + HDR_SIZE])
        (magic, _L, eid, _fmt, _flags, cb_id, lowrank, _r0,
         blocks, g_off, u_off, d_off, corr_off, _crc, _r1, _r2) = h
        if magic != MAGIC_EXPERT:
            sys.exit(f"bad expert magic at {off:#x}")
        if lowrank:
            sys.exit("v0 requires lowrank_id == 0")
        if eid == args.expert:
            break
        off += blocks * ALIGN
    else:
        sys.exit(f"expert {args.expert} not found in layer {args.layer}")

    books = load_codebooks(os.path.join(args.container, "codebooks.bin"),
                           entries, vec_dim)
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    body = bank[off + HDR_SIZE:off + blocks * ALIGN]
    offs = {"gate": g_off, "up": u_off, "down": d_off}
    scale_cursor = corr_off - HDR_SIZE

    # Codebooks in kind-major order so the CUDA side indexes [kind][stage][entry][dim]
    cb = np.stack([books[cb_id + k * stages + s]
                   for k in range(3) for s in range(stages)])
    cb.astype(np.float32).tofile(os.path.join(args.out, "codebooks.f32"))

    emitted = {}
    for k, kind in enumerate(KINDS):
        M, N = shapes[kind]
        nvec = M * N // vec_dim
        beg = offs[kind] - HDR_SIZE
        raw = np.frombuffer(body[beg:beg + nvec * stages], dtype=np.uint8)
        raw.tofile(os.path.join(args.out, f"idx_{kind}.u8"))

        sc_bytes = body[scale_cursor:scale_cursor + M * 2]
        scale_cursor += M * 2
        np.frombuffer(sc_bytes, dtype=np.uint16).tofile(
            os.path.join(args.out, f"scale_{kind}.f16"))
        sc = np.frombuffer(sc_bytes, dtype=np.float16).astype(np.float32)

        idx = unblock(raw, M, N, stages, vec_dim, block).astype(np.int64)
        recon = np.zeros((nvec, vec_dim), dtype=np.float32)
        for s in range(stages):
            recon += books[cb_id + k * stages + s][idx[:, s]]
        W = recon.reshape(M, N) * sc[:, None]

        x = rng.standard_normal(N).astype(np.float32)
        x.tofile(os.path.join(args.out, f"x_{kind}.f32"))
        (W @ x).astype(np.float32).tofile(os.path.join(args.out, f"ref_{kind}.f32"))
        emitted[kind] = dict(M=M, N=N, nvec=nvec, idx_bytes=nvec * stages,
                             cb_base_kind=k)

    json.dump(dict(stages=stages, entries=entries, vec_dim=vec_dim, block=block,
                   layer=args.layer, expert=int(eid), codebook_id=cb_id,
                   fmt=q["fmt"], kinds=emitted),
              open(os.path.join(args.out, "meta.json"), "w"), indent=2)
    print(json.dumps(dict(out=args.out, fmt=q["fmt"], stages=stages, block=block,
                          expert=int(eid), shapes=shapes), indent=2))


if __name__ == "__main__":
    main()
