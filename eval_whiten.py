#!/usr/bin/env python3
"""
PCA-whitening diagnostic for the LoRA/ArcFace cosine-cone collapse.

Whitening is the one post-hoc fix that is NON-monotonic (unlike temperature/rescale),
so it can actually change ranking. It centres, rotates to the PCA basis, and rescales
each axis by lambda^-power, re-inflating the directions ArcFace squashed. Fit on the
gallery (Radenovic et al. learned/PCA whitening for retrieval, arXiv:1711.02512),
applied to both gallery and query.

Diagnostic value: measure AKJ rank and eval_video_blur top-1, raw LoRA vs whitened,
across truncation dims and whitening power.
  - big recovery  -> discriminative signal survived the collapse; whitening (+ a mild
                     uniformity term) may suffice, retrain is optional.
  - little/none   -> true dimensional collapse (dead axes carry no signal); whitening
                     amplifies noise, must retrain with a spread objective.

power: 0.5 = full whitening (equalise variance), 0.25 = partial ("powered PCA"),
       0.0 = PCA rotation + truncation only (no rescale).
"""
import os, sys, json, subprocess, argparse
from collections import defaultdict
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--set", default="eval_video_blur")
ap.add_argument("--index", default="savedModels/dino_index_lora.faiss")
ap.add_argument("--meta",  default="savedModels/dino_meta_lora.json")
ap.add_argument("--ckpt",  default="savedModels/dino_lora_holdout.pth")
ap.add_argument("--dims",  type=int, nargs="+", default=[768, 256, 128, 64])
ap.add_argument("--power", type=float, nargs="+", default=[0.5, 0.25])
ap.add_argument("--eps",   type=float, default=1e-6)
ap.add_argument("--fit-sample", type=int, default=40000,
                help="Random gallery rows to fit whitening covariance on.")
args = ap.parse_args()


def load_vectors(index_path):
    cache = index_path + ".npy"
    if not (os.path.exists(cache)
            and os.path.getmtime(cache) >= os.path.getmtime(index_path)):
        print(f"exporting {index_path} -> {cache} (subprocess)...", flush=True)
        subprocess.run(
            [sys.executable, "-c",
             "import sys, numpy as np, faiss;"
             "idx = faiss.read_index(sys.argv[1]);"
             "np.save(sys.argv[2], idx.reconstruct_n(0, idx.ntotal))",
             index_path, cache], check=True)
    return np.load(cache, mmap_mode="r")


def base_name(folder):
    p = folder.split("-")
    while p and p[-1].isdigit():
        p.pop()
    return "-".join(p).lower()


def l2(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


VEC = np.asarray(load_vectors(args.index), dtype=np.float32)
meta = json.load(open(args.meta))
assert len(meta) == VEC.shape[0]
row_base = np.array([base_name(m["card_name"]) for m in meta])
vocab = sorted(set(row_base.tolist()))
vidx = {b: i for i, b in enumerate(vocab)}
inv = np.array([vidx[b] for b in row_base])
present = set(vocab)

# fit whitening basis on a gallery sample
rng = np.random.default_rng(0)
fit_idx = rng.choice(VEC.shape[0], size=min(args.fit_sample, VEC.shape[0]), replace=False)
Xf = VEC[fit_idx].astype(np.float64)
mean = Xf.mean(axis=0)
cov = np.cov((Xf - mean).T)
eigval, eigvec = np.linalg.eigh(cov)              # ascending
order = np.argsort(-eigval)                        # descending
eigval, eigvec = eigval[order], eigvec[:, order]

import cv2
from yugioh_utils import DINOv2Extractor
EXT = DINOv2Extractor(lora_checkpoint=args.ckpt)

# embed eval crops once
crops_dir = os.path.join(args.set, "crops")
manifest = json.load(open(os.path.join(args.set, "manifest.json")))
Q, GT = [], []
for m in manifest:
    gt = base_name(m["label"] + "-0-0")
    if gt not in present:
        continue
    img = cv2.imread(os.path.join(crops_dir, m["file"]))
    Q.append(EXT.extract_array(img)); GT.append(gt)
Q = np.asarray(Q, dtype=np.float32); n = len(Q)
akj = "arcana-knight-joker"
akj_mask = np.array([g == akj for g in GT])


def card_best(sims):
    best = np.full(len(vocab), -np.inf, dtype=np.float32)
    np.maximum.at(best, inv, sims.astype(np.float32))
    return best


def evaluate(Gw, Qw, tag):
    t1 = t5 = 0
    akj_ranks = []
    for i in range(n):
        best = card_best(Gw @ Qw[i])
        order_c = np.argsort(-best)
        gt = GT[i]
        t1 += vocab[order_c[0]] == gt
        top5 = {vocab[j] for j in order_c[:5]}
        t5 += gt in top5
        if akj_mask[i]:
            akj_ranks.append(int((best > best[vidx[gt]]).sum()))
    ar = np.array(akj_ranks)
    akj_str = (f"AKJ rank med {np.median(ar):>7.0f} mean {ar.mean():>8.1f} "
               f"best {ar.min():>6.0f}") if len(ar) else "AKJ n/a"
    print(f"  {tag:<22} top1 {t1:>3}/{n} {100*t1/n:>5.1f}%  "
          f"top5 {t5:>3}/{n} {100*t5/n:>5.1f}%  {akj_str}")


print(f"\n{args.set}: {n} crops  ({akj_mask.sum()} AKJ)   fit on {len(fit_idx)} gallery rows\n")
# raw LoRA baseline (no whitening)
evaluate(l2(VEC), l2(Q), "raw LoRA")

for d in args.dims:
    U = eigvec[:, :d]
    for p in args.power:
        scale = 1.0 / np.power(eigval[:d] + args.eps, p)
        W = (U * scale).astype(np.float32)          # (768, d)
        Gw = l2(((VEC - mean) @ W).astype(np.float32))
        Qw = l2(((Q - mean) @ W).astype(np.float32))
        evaluate(Gw, Qw, f"whiten d={d} p={p}")
