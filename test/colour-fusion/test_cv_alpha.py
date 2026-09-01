#!/usr/bin/env python3
"""
Is the colour-fusion gain real, or fitted to 52 crops?

`test_colour_features.py` sweeps 6 descriptors x 8 alphas and reports the best,
which is a tuned number: the same 52 crops chose the descriptor AND the weight.
This picks alpha honestly by cross-validation, and separately checks whether
weighting colour by blur beats a fixed weight.

Two questions:

  1. Blur-adaptive alpha. Colour helps blurry crops and slightly hurts sharp
     ones, so alpha should arguably track sharpness. Does it?
  2. Held-out alpha. Choose alpha on 4 folds, score the 5th. Whatever survives
     is what fusion would actually be worth on unseen crops.

Requires results/colour_db.npz, written by test_colour_features.py.

Usage:
  python test_cv_alpha.py
"""

import os
import sys
import json
import argparse
import subprocess

import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
os.chdir(REPO)

ap = argparse.ArgumentParser()
ap.add_argument("--index", default="savedModels/dino_index.faiss")
ap.add_argument("--meta",  default="savedModels/dino_meta.json")
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--seed",  type=int, default=0)
args = ap.parse_args()

ART = (0.19, 0.68, 0.09, 0.91)
ALPHAS = [1.0, 0.95, 0.9, 0.85, 0.8, 0.7, 0.5]


def card_key(folder):
    p = folder.split("-")
    while p and p[-1].isdigit():
        p.pop()
    return "-".join(p).lower()


def load_index(index_path, meta_path):
    cache = index_path + ".npy"
    if not (os.path.exists(cache)
            and os.path.getmtime(cache) >= os.path.getmtime(index_path)):
        subprocess.run(
            [sys.executable, "-c",
             "import sys, numpy as np, faiss;"
             "i = faiss.read_index(sys.argv[1]);"
             "np.save(sys.argv[2], i.reconstruct_n(0, i.ntotal))",
             index_path, cache], check=True)
    vec = np.load(cache, mmap_mode="r")
    meta = json.load(open(meta_path))
    seen, rows = set(), []
    for i, m in enumerate(meta):
        if m["abs_path"] in seen:
            continue
        seen.add(m["abs_path"])
        rows.append(i)
    keys = np.array([card_key(meta[i]["card_name"]) for i in rows])
    _, first = np.unique(keys, return_index=True)
    first = np.sort(first)
    return np.asarray(vec[[rows[i] for i in first]], np.float32), keys[first]


def art_of(card):
    h, w = card.shape[:2]
    return card[int(ART[0] * h):int(ART[1] * h), int(ART[2] * w):int(ART[3] * w)]


def _unit(v):
    v = v - v.mean()
    return (v / max(1e-9, float(np.linalg.norm(v)))).astype(np.float32)


def _grid(img, n=6):
    return cv2.resize(img, (n, n), interpolation=cv2.INTER_AREA).ravel()


def _rank_transform(ch):
    flat = ch.reshape(-1)
    order = np.argsort(flat, kind="stable")
    ranks = np.empty_like(order, dtype=np.float32)
    ranks[order] = np.arange(len(flat), dtype=np.float32)
    return (ranks / max(1.0, len(flat) - 1) * 255.0).reshape(ch.shape)


def desc_chroma(card):
    a = cv2.cvtColor(art_of(card), cv2.COLOR_BGR2LAB).astype(np.float32)
    return _unit(_grid(a[:, :, 1:]))


def desc_rank(card):
    a = cv2.cvtColor(art_of(card), cv2.COLOR_BGR2LAB).astype(np.float32)
    for c in range(3):
        a[:, :, c] = _rank_transform(a[:, :, c])
    return _unit(_grid(a))


DESCS = {"chroma": desc_chroma, "rank": desc_rank}

CACHE = os.path.join(HERE, "results", "colour_db.npz")
if not os.path.exists(CACHE):
    print(f"missing {CACHE} — run test_colour_features.py first")
    sys.exit(1)

print("loading index...", flush=True)
U, KEYS = load_index(args.index, args.meta)
DB = np.load(CACHE)
print(f"  {len(KEYS)} cards")

from yugioh_utils import DINOv2Extractor
ex = DINOv2Extractor(lora_checkpoint=None)

# (target row, dino vector, {descriptor: colour vector}, sharpness)
rows = []
for s in ("eval_real", "eval_video"):
    mp = os.path.join(s, "manifest.json")
    if not os.path.exists(mp):
        continue
    for m in json.load(open(mp)):
        crop = cv2.imread(os.path.join(s, "crops", m["file"]))
        if crop is None:
            continue
        t = np.where(KEYS == card_key(m["label"] + "-0-0"))[0]
        if not len(t):
            continue
        card = cv2.resize(crop, (500, 730))
        grey = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
        rows.append((int(t[0]), ex.extract_array(card),
                     {k: fn(card) for k, fn in DESCS.items()},
                     float(cv2.Laplacian(grey, cv2.CV_64F).var()), s))

n = len(rows)
sharp = np.array([r[3] for r in rows])
print(f"\n{n} crops; sharpness p25 {np.percentile(sharp,25):.0f} "
      f"median {np.median(sharp):.0f} p75 {np.percentile(sharp,75):.0f}")


def hits(idxs, k, alpha_fn):
    h = {"eval_real": 0, "eval_video": 0}
    for i in idxs:
        t, qd, qc, sp, s = rows[i]
        a = alpha_fn(sp)
        h[s] += int(np.argmax(a * (U @ qd) + (1 - a) * (DB[k] @ qc[k]))) == t
    return h


# ---------------------------------------------------------------------------
# 1. Does a blur-adaptive weight beat a fixed one?
# ---------------------------------------------------------------------------
RULES = [
    ("fixed alpha=1.0 (DINO only)", lambda s: 1.0),
    ("fixed alpha=0.85",            lambda s: 0.85),
    ("fixed alpha=0.70",            lambda s: 0.70),
    ("adaptive: sharp>300 -> 0.95 else 0.60", lambda s: 0.95 if s > 300 else 0.60),
    ("adaptive: sharp>600 -> 0.95 else 0.60", lambda s: 0.95 if s > 600 else 0.60),
    ("adaptive: smooth in log sharpness",
     lambda s: float(np.clip(0.55 + 0.45 * (np.log10(max(s, 1)) - 1.5) / 1.5, 0.55, 0.97))),
]
allidx = list(range(n))
print(f"\n=== fixed vs blur-adaptive alpha ===")
print(f"{'rule':<42} {'eval_real':>11} {'eval_video':>11} {'overall':>9}")
print("-" * 76)
for k in DESCS:
    for name, fn in RULES:
        h = hits(allidx, k, fn)
        nr = sum(1 for r in rows if r[4] == "eval_real")
        nv = n - nr
        tot = h["eval_real"] + h["eval_video"]
        print(f"{k + ': ' + name:<42} {100*h['eval_real']/max(1,nr):>10.1f}% "
              f"{100*h['eval_video']/max(1,nv):>10.1f}% {100*tot/n:>8.1f}%")
    print()

# ---------------------------------------------------------------------------
# 2. Held-out alpha
# ---------------------------------------------------------------------------
print(f"=== {args.folds}-fold CV: alpha chosen on the other folds ===")
rng = np.random.default_rng(args.seed)
folds = np.array_split(rng.permutation(n), args.folds)
for k in DESCS:
    base = fused = 0
    print(f"\n  {k}")
    for f, te in enumerate(folds):
        tr = np.concatenate([folds[j] for j in range(args.folds) if j != f])
        best = max(ALPHAS, key=lambda a: sum(hits(tr, k, lambda s: a).values()))
        hd = sum(hits(te, k, lambda s: 1.0).values())
        hf = sum(hits(te, k, lambda s: best).values())
        base += hd
        fused += hf
        print(f"    fold {f}: alpha*={best:<5} held-out DINO {hd}/{len(te)}  fused {hf}/{len(te)}")
    print(f"    pooled: DINO {base}/{n} = {100*base/n:.1f}%   "
          f"fused {fused}/{n} = {100*fused/n:.1f}%   "
          f"delta {100*(fused-base)/n:+.1f}pp ({fused-base:+d} crops)")

print(f"\nn={n}, one crop is {100/n:.1f}pp. Compare the CV delta, not the swept best.")
