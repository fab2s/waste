#!/usr/bin/env python3
# logit_diff.py — compare two logit vectors dumped by tests/test_forward.
#
# Reason this exists: "2-bit quality is a separate question" is not an answer, and
# a perplexity harness needs a dataset this package does not carry. Two logit
# vectors over the same prompt, produced by the engine's own forward pass, give a
# quality signal that costs one run per container and needs no reference model.
#
# Read the metrics as a set, not individually:
#   top-1 agreement   does greedy decoding pick the same token at all
#   top-k overlap     how much of the candidate set survives
#   KL(A||B)          divergence in nats over the full distribution
#   rel L2            raw logit distortion, comparable to verify_container's figure
#
# A container can hold top-1 while its distribution moves a long way, which shows
# up as small top-1 disagreement and large KL. That combination means greedy
# decoding looks fine and sampling does not.
#
#   ./logit_diff.py a.bin b.bin [--vocab 163840] [--labels VQ3R VQ2R]
#
# SPDX-License-Identifier: Apache-2.0
import argparse
import sys

import numpy as np


def softmax(x):
    x = x.astype(np.float64) - x.max()
    e = np.exp(x)
    return e / e.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--vocab", type=int, default=0, help="0 = infer from file size")
    ap.add_argument("--labels", nargs=2, default=("A", "B"))
    ap.add_argument("--topk", type=int, default=10)
    args = ap.parse_args()

    a = np.fromfile(args.a, dtype=np.float32)
    b = np.fromfile(args.b, dtype=np.float32)
    if a.size != b.size:
        sys.exit(f"size mismatch: {a.size} vs {b.size} floats")
    if args.vocab and a.size != args.vocab:
        sys.exit(f"expected {args.vocab} floats, got {a.size}")
    la, lb = args.labels

    pa, pb = softmax(a), softmax(b)
    # KL is asymmetric; report both so neither direction can flatter the result.
    eps = 1e-40
    kl_ab = float(np.sum(pa * np.log((pa + eps) / (pb + eps))))
    kl_ba = float(np.sum(pb * np.log((pb + eps) / (pa + eps))))

    ta, tb = int(a.argmax()), int(b.argmax())
    k = args.topk
    ka, kb = set(np.argsort(-a)[:k].tolist()), set(np.argsort(-b)[:k].tolist())
    rel = float(np.linalg.norm(a - b) / np.linalg.norm(a))

    print(f"| metric | value |")
    print(f"|---|---|")
    print(f"| vocab | {a.size} |")
    print(f"| top-1 {la} / {lb} | {ta} / {tb} — {'AGREE' if ta == tb else 'DIFFER'} |")
    print(f"| top-1 probability | {pa[ta]:.4f} / {pb[tb]:.4f} |")
    print(f"| top-{k} overlap | {len(ka & kb)}/{k} |")
    print(f"| KL({la}||{lb}) | {kl_ab:.4f} nats |")
    print(f"| KL({lb}||{la}) | {kl_ba:.4f} nats |")
    print(f"| rel L2 of logits | {rel:.4%} |")
    # A distribution can keep its argmax while moving a long way underneath it.
    if ta == tb and kl_ab > 0.1:
        print()
        print(f"Top-1 agrees but KL is {kl_ab:.2f} nats: greedy decoding is a weaker "
              "test than sampling here.")


if __name__ == "__main__":
    main()
