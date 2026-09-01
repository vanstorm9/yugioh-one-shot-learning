#!/usr/bin/env python3
"""
Can a colour feature complement DINOv2, and does illumination normalisation
make it capture-robust?

Motivation. DINOv2 is close to colour-blind by design: rotating a card's hue by
180 degrees only drops self-similarity to 0.9695, less than the gap between two
unrelated cards (p99 0.44 centred). Colour is meanwhile almost perfectly
blur-invariant (0.997 across the blur gap, against DINOv2's 0.842). That looks
like an obvious complement for the blurry regime.

It is not, at least not naively. On a synthetic test — a blurred copy of the very
image in the index — colour alone scored 100% top-1 over 14,481 cards. On real
photographs the same descriptor scored 51.5% on eval_real and 0.0% on eval_video.
The synthetic number was self-retrieval: colour barely changes under blur, so the
descriptor was matching itself.

The reason real photos break it is that colour is blur-robust but NOT
capture-robust. White balance, exposure, glare, sleeves and print variants all
move it — the Arcana Knight Joker in the test footage is a foil with silver name
text where the database scan is a common print with black text.

So this tests descriptors designed to survive those shifts, ranked on real
photographs rather than on synthetic degradations.

  lab6        6x6 grid of mean Lab, mean-centred (the naive baseline)
  greyworld   grey-world white balance first, then lab6
  zscore      per-channel standardisation inside the art region, then grid
  chroma      chromaticity only: a,b channels, L discarded
  rank        per-channel rank transform, then grid — invariant to ANY monotonic
              per-channel mapping, which is what exposure and white balance are
  hist_ab     joint a-b histogram, ignoring spatial layout entirely

Note on fusion: concatenating weighted unit-norm blocks and taking cosine is
algebraically the same as a weighted sum of the two cosines, so only the weight
is swept here rather than building a separate concatenation path.

Usage:
  python test_colour_features.py
  python test_colour_features.py --alphas 1.0 0.9 0.8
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
ap.add_argument("--alphas", type=float, nargs="+",
                default=[1.0, 0.95, 0.9, 0.85, 0.8, 0.7, 0.5, 0.0])
ap.add_argument("--out", default=os.path.join(HERE, "results"))
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

ART = (0.19, 0.68, 0.09, 0.91)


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
    sel = [rows[i] for i in first]
    return (np.asarray(vec[sel], np.float32), keys[first],
            [meta[i]["abs_path"] for i in sel])


print("loading index...", flush=True)
U, KEYS, PATHS = load_index(args.index, args.meta)
print(f"  {len(KEYS)} cards")


# ---------------------------------------------------------------------------
# Descriptors
# ---------------------------------------------------------------------------
def art_of(card):
    h, w = card.shape[:2]
    return card[int(ART[0] * h):int(ART[1] * h), int(ART[2] * w):int(ART[3] * w)]


def _unit(v):
    v = v - v.mean()
    return (v / max(1e-9, float(np.linalg.norm(v)))).astype(np.float32)


def _grid(img, n=6):
    return cv2.resize(img, (n, n), interpolation=cv2.INTER_AREA).ravel()


def _greyworld(bgr):
    """Scale each channel to a common mean: cancels a global illuminant."""
    f = bgr.astype(np.float32)
    m = f.reshape(-1, 3).mean(0)
    g = float(m.mean())
    return np.clip(f * (g / np.maximum(1e-6, m)), 0, 255).astype(np.uint8)


def _rank_transform(ch):
    """
    Replace each value by its rank within the region.

    Invariant to ANY monotonic per-channel mapping, which is what exposure
    changes and white balance are, so it keeps only the ordering of colours.
    """
    flat = ch.reshape(-1)
    order = np.argsort(flat, kind="stable")
    ranks = np.empty_like(order, dtype=np.float32)
    ranks[order] = np.arange(len(flat), dtype=np.float32)
    return (ranks / max(1.0, len(flat) - 1) * 255.0).reshape(ch.shape)


def desc_lab6(card):
    a = cv2.cvtColor(art_of(card), cv2.COLOR_BGR2LAB).astype(np.float32)
    return _unit(_grid(a))


def desc_greyworld(card):
    a = cv2.cvtColor(_greyworld(art_of(card)), cv2.COLOR_BGR2LAB).astype(np.float32)
    return _unit(_grid(a))


def desc_zscore(card):
    a = cv2.cvtColor(art_of(card), cv2.COLOR_BGR2LAB).astype(np.float32)
    for c in range(3):
        ch = a[:, :, c]
        a[:, :, c] = (ch - ch.mean()) / max(1e-6, ch.std())
    return _unit(_grid(a))


def desc_chroma(card):
    a = cv2.cvtColor(art_of(card), cv2.COLOR_BGR2LAB).astype(np.float32)
    return _unit(_grid(a[:, :, 1:]))          # a,b only; luminance discarded


def desc_rank(card):
    a = cv2.cvtColor(art_of(card), cv2.COLOR_BGR2LAB).astype(np.float32)
    for c in range(3):
        a[:, :, c] = _rank_transform(a[:, :, c])
    return _unit(_grid(a))


def desc_hist_ab(card):
    a = cv2.cvtColor(art_of(card), cv2.COLOR_BGR2LAB)
    h = cv2.calcHist([a], [1, 2], None, [12, 12], [0, 256, 0, 256]).ravel()
    return _unit(np.sqrt(h))                   # sqrt tames dominant bins


DESCS = {"lab6": desc_lab6, "greyworld": desc_greyworld, "zscore": desc_zscore,
         "chroma": desc_chroma, "rank": desc_rank, "hist_ab": desc_hist_ab}


# ---------------------------------------------------------------------------
# Build the database side once per descriptor
# ---------------------------------------------------------------------------
CACHE = os.path.join(args.out, "colour_db.npz")
if os.path.exists(CACHE):
    z = np.load(CACHE)
    DB = {k: z[k] for k in DESCS}
    print("colour database loaded from cache")
else:
    DB = {k: [] for k in DESCS}
    for n, p in enumerate(PATHS):
        im = cv2.imread(p)
        card = cv2.resize(im, (500, 730)) if im is not None else np.zeros((730, 500, 3), np.uint8)
        for k, fn in DESCS.items():
            DB[k].append(fn(card))
        if (n + 1) % 3000 == 0:
            print(f"  {n+1}/{len(PATHS)}", flush=True)
    DB = {k: np.stack(v) for k, v in DB.items()}
    np.savez_compressed(CACHE, **DB)
    print(f"wrote {CACHE}")

from yugioh_utils import DINOv2Extractor
ex = DINOv2Extractor(lora_checkpoint=None)

# ---------------------------------------------------------------------------
# Real photographs
# ---------------------------------------------------------------------------
QUERIES = {}
for s in ("eval_real", "eval_video"):
    mp = os.path.join(s, "manifest.json")
    if not os.path.exists(mp):
        continue
    rows = []
    for m in json.load(open(mp)):
        crop = cv2.imread(os.path.join(s, "crops", m["file"]))
        if crop is None:
            continue
        gt = card_key(m["label"] + "-0-0")
        t = np.where(KEYS == gt)[0]
        if not len(t):
            continue
        card = cv2.resize(crop, (500, 730))
        rows.append((int(t[0]), ex.extract_array(card),
                     {k: fn(card) for k, fn in DESCS.items()}))
    QUERIES[s] = rows
    print(f"{s}: {len(rows)} crops")

sets = list(QUERIES)
print(f"\n=== colour descriptor ALONE, real photographs vs {len(KEYS)}-card database ===")
print(f"{'descriptor':<11} " + "".join(f"{s:>14}" for s in sets))
print("-" * (11 + 14 * len(sets)))
for k in DESCS:
    line = f"{k:<11} "
    for s in sets:
        hit = sum(int(np.argmax(DB[k] @ q[2][k])) == q[0] for q in QUERIES[s])
        line += f"{100*hit/max(1,len(QUERIES[s])):>13.1f}%"
    print(line)

print(f"\n=== fused with DINOv2: alpha * dino + (1-alpha) * colour ===")
best = {}
for k in DESCS:
    print(f"\n  {k}")
    print(f"  {'alpha':>6} " + "".join(f"{s:>14}" for s in sets))
    for a in args.alphas:
        line = f"  {a:>6.2f} "
        tot = 0
        for s in sets:
            hit = 0
            for t, qd, qc in QUERIES[s]:
                sc = a * (U @ qd) + (1 - a) * (DB[k] @ qc[k])
                hit += int(np.argmax(sc)) == t
            line += f"{100*hit/max(1,len(QUERIES[s])):>13.1f}%"
            tot += hit
        print(line)
        if best.get(k, (None, -1))[1] < tot:
            best[k] = (a, tot)

n_all = sum(len(QUERIES[s]) for s in sets)
print(f"\n=== best fusion per descriptor (of {n_all} crops total) ===")
print(f"{'descriptor':<11} {'alpha':>7} {'correct':>9} {'overall':>9}")
print("-" * 40)
base = 0
for t, qd, _ in [q for s in sets for q in QUERIES[s]]:
    base += int(np.argmax(U @ qd)) == t
print(f"{'DINO only':<11} {1.0:>7.2f} {base:>9} {100*base/n_all:>8.1f}%")
for k, (a, tot) in sorted(best.items(), key=lambda kv: -kv[1][1]):
    print(f"{k:<11} {a:>7.2f} {tot:>9} {100*tot/n_all:>8.1f}%")
print(f"\nn={n_all}, so one crop is {100/n_all:.1f}pp — treat small gaps as noise.")
