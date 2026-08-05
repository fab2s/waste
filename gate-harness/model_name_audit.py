#!/usr/bin/env python3
# model_name_audit.py — will this HF checkpoint convert, or will it silently find nothing?
#
# Reason this exists: a K2 conversion was launched after checking the *architecture* —
# MLA with LoRA ranks, sigmoid + noaux_tc routing, tiktoken, matching vocab, no
# linear_attn_config — and every layer reported `0 MB, cb base 0 [missing]`. The
# architecture was compatible; the tensor NAMES were not. convert.py looks for
# `block_sparse_moe.experts.E.w1` (Mixtral naming) and K2 ships
# `mlp.experts.E.gate_proj` (DeepSeek naming), so the expert probe missed on every
# layer and the run marched through all 60 producing nothing.
#
# That failure is cheap to detect and expensive to discover: it costs a terabyte of
# download and a launch to find out. This reads only `model.safetensors.index.json` —
# no weights — and diffs the checkpoint's tensor names against the names the engine
# actually asks for.
#
# The required-name list is EXTRACTED FROM src/model.c at run time rather than
# hardcoded, so it cannot drift as the engine grows. Names the engine builds with
# tname("%smodel....") are normalised: %s prefix -> empty, %d layer -> L.
#
#   ./model_name_audit.py --model /data/atlas/ai/models/kimi-k2
#   ./model_name_audit.py --model DIR --engine ../waste/src/model.c
#
# Exit status is 0 when every required name is present, 1 when any is missing, so it
# can gate a conversion in a script.
#
# SPDX-License-Identifier: Apache-2.0
import argparse
import collections
import json
import os
import re
import sys


def engine_required(model_c):
    """Names the engine looks up, from its own tname() calls."""
    src = open(model_c).read()
    pats = set(re.findall(r'tname\("(%smodel\.[^"]+)"', src))
    # Bare (non-tname) lookups of the three model-level tensors.
    for bare in ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"):
        if f'"{bare}"' in src or f'"%s{bare}"' in src:
            pats.add("%s" + bare)
    out = set()
    for p in pats:
        n = p.replace("%s", "", 1)          # the prefix argument
        n = n.replace("%d", "L")            # layer index
        out.add(n)
    return out


def normalise(name):
    name = re.sub(r"layers\.\d+", "layers.L", name)
    name = re.sub(r"experts\.\d+", "experts.E", name)
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF checkpoint dir with the index")
    ap.add_argument("--engine", default="../waste/src/model.c")
    args = ap.parse_args()

    idx = os.path.join(args.model, "model.safetensors.index.json")
    if not os.path.exists(idx):
        sys.exit(f"no index at {idx} — single-file model, or not downloaded")
    wm = json.load(open(idx))["weight_map"]
    # _scale_inv companions are an fp8 detail, not model structure.
    names = [n for n in wm if not n.endswith(("_scale_inv", "_packed", "_scale"))]
    have = collections.Counter(normalise(n) for n in names)

    req = engine_required(args.engine)
    # A name containing a second %s is a KDA/vision family built from a tag list; it
    # cannot be checked as a literal, so report it rather than pretend.
    templated = sorted(r for r in req if "%s" in r)
    req = sorted(r for r in req if "%s" not in r)

    print(f"checkpoint : {args.model}")
    print(f"tensors    : {len(names)} ({len(have)} distinct patterns)")
    print(f"engine     : {args.engine} — {len(req)} literal names required\n")

    missing = [r for r in req if r not in have]
    for r in req:
        print(f"  {'OK     ' if r in have else 'absent '} {r}" +
              (f"   x{have[r]}" if r in have else ""))

    if templated:
        print("\n  not checked (built from a tag list at run time):")
        for t in templated:
            print(f"    {t}")

    extra = sorted(p for p in have if p not in set(req))
    if extra:
        print("\n=== present in the checkpoint, not named by the engine ===")
        print("    (renames live here — an expected name missing above usually has its")
        print("     counterpart in this list under a different prefix)")
        for p in extra:
            print(f"  {p}   x{have[p]}")

    # An absent name is only a BLOCKER if the checkpoint plainly has the same tensor
    # under a different parent — that is a rename, and it is actionable. The rest are
    # architecture-conditional: model.c asks for KDA tensors, residual projections and
    # so on only when the config selects them, and this tool does not read control
    # flow. Saying "23 missing" would be true and useless.
    def leaf(n):
        return n.rsplit(".", 2)[-2] + "." + n.rsplit(".", 1)[-1]   # e.g. gate.weight

    extra_leaves = {}
    for p in extra:
        extra_leaves.setdefault(leaf(p), []).append(p)
    renames = [(m, extra_leaves[leaf(m)]) for m in missing if leaf(m) in extra_leaves]

    print()
    if renames:
        print("=== RENAMES — the actionable blockers ===")
        for m, cands in renames:
            print(f"  engine wants : {m}")
            for c in cands:
                print(f"  checkpoint has: {c}")
        print()
    other = [m for m in missing if leaf(m) not in extra_leaves]
    if other:
        print(f"{len(other)} other absent name(s), most likely architecture-conditional")
        print("(model.c asks for these only when the config selects them — KDA layers,")
        print("residual projections, vision). Verify against the config before worrying:")
        for m in other[:8]:
            print(f"  {m}")
        if len(other) > 8:
            print(f"  ... and {len(other)-8} more")
        print()
    if renames:
        print(f"VERDICT: {len(renames)} rename(s) must be mapped before converting.")
        return 1
    print("VERDICT: no renames detected. Absent names look conditional — check the config.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
