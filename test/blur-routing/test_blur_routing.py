#!/usr/bin/env python3
"""
Route on blur: when the crop is too blurry, switch to a colour-led prediction.

The idea is sound in principle. DINOv2 degrades to pose-matching under blur
(10.5% on eval_video) while colour is 0.997 blur-invariant and reaches 42.1%
there, so the two signals should be weighted differently in the two regimes.

Three questions, in the order that decides it:

  1. Can sharpness PREDICT when DINOv2 is wrong? If a blur measure cannot
     separate the crops DINOv2 gets right from the ones it gets wrong, no
     threshold on it can route usefully, and everything after this is moot.
     Reported as ROC AUC: 0.5 is a coin flip, 1.0 is perfect.

  2. Which blur measure? Laplacian variance is scale-dependent, so the value
     depends entirely on where it is measured. Three candidates: the card at
     working resolution, the card at DINOv2's actual 224x224 input, and the
     title strip that title_ocr already gates on.

  3. Does a two-regime switch beat one fixed blend? Compared under 5-fold CV,
     because a switch has three free parameters (threshold plus an alpha per
     regime) against one, and on 52 crops that extra freedom will happily fit
     noise. An earlier arbitrary-threshold version of this scored WORSE than a
     fixed alpha (50.0% against 53.8%), which is what prompted a proper sweep.

Needs results/../colour-shade-invariance/results/shade_db.npz (chroma column),
built by test/colour-shade-invariance/test_shade_invariance.py.

Usage:
  python test_blur_routing.py
"""

import os
import sys
import json
import argparse
import subprocess
import itertools

import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
os.chdir(REPO)

ap = argparse.ArgumentParser()
ap.add_argument("--index", default="savedModels/dino_index.faiss")
ap.add_argument("--meta",  default="savedModels/dino_meta.json")
ap.add_argument("--desc",  default="chroma")
ap.add_argument("--folds", type=int, default=5)
args = ap.parse_args()

OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

ART = (0.19, 0.68, 0.09, 0.91)
# Same strip title_ocr.py reads, so "strip sharpness" means the same thing here.
TITLE = (0.038, 0.108, 0.050, 0.840)
ALPHAS = [1.0, 0.95, 0.9, 0.85, 0.8, 0.7, 0.5, 0.0]
DB_CACHE = os.path.join(REPO, "test", "colour-shade-invariance", "results", "shade_db.npz")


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
    v = np.asarray(v, np.float32).ravel()
    v = v - v.mean()
    return (v / max(1e-9, float(np.linalg.norm(v)))).astype(np.float32)


def desc_chroma(art):
    a = cv2.cvtColor(art, cv2.COLOR_BGR2LAB).astype(np.float32)
    return _unit(cv2.resize(a[:, :, 1:], (6, 6), interpolation=cv2.INTER_AREA))


def lapvar(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def sharpness_measures(card):
    h, w = card.shape[:2]
    ty0, ty1 = int(TITLE[0] * h), int(TITLE[1] * h)
    tx0, tx1 = int(TITLE[2] * w), int(TITLE[3] * w)
    return {
        "card@500x730": lapvar(card),
        "card@224":     lapvar(cv2.resize(card, (224, 224), interpolation=cv2.INTER_AREA)),
        "title strip":  lapvar(card[ty0:ty1, tx0:tx1]),
    }


if not os.path.exists(DB_CACHE):
    print(f"missing {DB_CACHE}\nrun test/colour-shade-invariance/test_shade_invariance.py first")
    sys.exit(1)

print("loading index...", flush=True)
U, KEYS = load_index(args.index, args.meta)
DBC = np.load(DB_CACHE)[args.desc]
print(f"  {len(KEYS)} cards, colour descriptor '{args.desc}'")

from yugioh_utils import DINOv2Extractor
ex = DINOv2Extractor(lora_checkpoint=None)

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
        rows.append({"target": int(t[0]), "dino": ex.extract_array(card),
                     "col": desc_chroma(art_of(card)),
                     "sharp": sharpness_measures(card), "set": s})

n = len(rows)
SETS = ["eval_real", "eval_video"]
NS = {s: sum(1 for r in rows if r["set"] == s) for s in SETS}
MEASURES = list(rows[0]["sharp"])
print(f"{n} crops ({NS['eval_real']} real, {NS['eval_video']} video)")


def dino_scores(r):
    return U @ r["dino"]


def col_scores(r):
    return DBC @ r["col"]


for r in rows:
    r["ds"] = dino_scores(r)
    r["cs"] = col_scores(r)
    r["dino_ok"] = int(np.argmax(r["ds"])) == r["target"]
    r["col_ok"] = int(np.argmax(r["cs"])) == r["target"]


# ---------------------------------------------------------------------------
# 1. Can sharpness predict DINOv2 failure at all?
# ---------------------------------------------------------------------------
def auc(scores, labels):
    """P(score higher for a positive) — Mann-Whitney, ties at 0.5."""
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return wins / (len(pos) * len(neg))


ok = [r["dino_ok"] for r in rows]
print(f"\n=== 1. does sharpness predict whether DINOv2 is right? ===")
print(f"DINOv2 correct on {sum(ok)}/{n} crops")
print(f"{'measure':<15} {'AUC':>7} {'median if right':>17} {'median if wrong':>17}")
print("-" * 60)
for mname in MEASURES:
    sc = [r["sharp"][mname] for r in rows]
    a = auc(sc, ok)
    mr = np.median([s for s, l in zip(sc, ok) if l])
    mw = np.median([s for s, l in zip(sc, ok) if not l])
    print(f"{mname:<15} {a:>7.3f} {mr:>17.1f} {mw:>17.1f}")
print("AUC 0.5 = sharpness says nothing about whether DINOv2 is right.")
print("A routing rule can only work to the extent this is above 0.5.")

# Does colour take over exactly where DINOv2 fails? That is the premise.
print(f"\ncolour correct on {sum(r['col_ok'] for r in rows)}/{n}")
both = sum(r["dino_ok"] and r["col_ok"] for r in rows)
donly = sum(r["dino_ok"] and not r["col_ok"] for r in rows)
conly = sum(r["col_ok"] and not r["dino_ok"] for r in rows)
neither = n - both - donly - conly
print(f"  both right {both}   DINO only {donly}   COLOUR only {conly}   neither {neither}")
print(f"  a perfect router would reach {both + donly + conly}/{n} "
      f"= {100*(both+donly+conly)/n:.1f}% — the ceiling for ANY switch on these two")


# ---------------------------------------------------------------------------
# 2/3. Fixed blend vs two-regime switch, both chosen by CV
# ---------------------------------------------------------------------------
def fused_ok(r, a):
    return int(np.argmax(a * r["ds"] + (1 - a) * r["cs"])) == r["target"]


def switch_ok(r, mname, thr, a_sharp, a_blur):
    a = a_sharp if r["sharp"][mname] >= thr else a_blur
    return fused_ok(r, a)


THRS = {m: [float(np.percentile([r["sharp"][m] for r in rows], p))
            for p in (20, 30, 40, 50, 60, 70, 80)] for m in MEASURES}

print(f"\n=== 2/3. held-out comparison ({args.folds}-fold CV) ===")
print("Each rule's parameters are chosen on 4 folds and scored on the 5th, so a")
print("switch pays for its extra freedom. 'in-sample' is the tuned number for")
print("reference — the gap between the two columns is the overfitting.")
rng = np.random.default_rng(0)
folds = np.array_split(rng.permutation(n), args.folds)

RULES = [("DINO only", None), ("fixed alpha", "fixed")] + \
        [(f"switch on {m}", m) for m in MEASURES]

print(f"\n{'rule':<24} {'in-sample':>11} {'held-out':>10} {'vs DINO':>9} {'params':>8}")
print("-" * 66)
results = {}
for label, kind in RULES:
    if kind is None:
        insample = sum(r["dino_ok"] for r in rows)
        heldout, npar = insample, 0
    elif kind == "fixed":
        insample = max(sum(fused_ok(r, a) for r in rows) for a in ALPHAS)
        heldout, npar = 0, 1
        for f, te in enumerate(folds):
            tr = [rows[i] for i in np.concatenate(
                [folds[j] for j in range(args.folds) if j != f])]
            a = max(ALPHAS, key=lambda a: sum(fused_ok(r, a) for r in tr))
            heldout += sum(fused_ok(rows[i], a) for i in te)
    else:
        m = kind
        grid = list(itertools.product(THRS[m], ALPHAS, ALPHAS))
        insample = max(sum(switch_ok(r, m, *g) for r in rows) for g in grid)
        heldout, npar = 0, 3
        for f, te in enumerate(folds):
            tr = [rows[i] for i in np.concatenate(
                [folds[j] for j in range(args.folds) if j != f])]
            g = max(grid, key=lambda g: sum(switch_ok(r, m, *g) for r in tr))
            heldout += sum(switch_ok(rows[i], m, *g) for i in te)
    results[label] = heldout
    base = sum(r["dino_ok"] for r in rows)
    print(f"{label:<24} {100*insample/n:>10.1f}% {100*heldout/n:>9.1f}% "
          f"{100*(heldout-base)/n:>+8.1f}pp {npar:>8}")

print(f"\nn={n}, one crop is {100/n:.1f}pp.")

# What the best fixed alpha actually does per regime — is a switch even needed?
print(f"\n=== why: does a fixed alpha already handle both regimes? ===")
m = "card@224"
thr = float(np.median([r["sharp"][m] for r in rows]))
sharp_rows = [r for r in rows if r["sharp"][m] >= thr]
blur_rows = [r for r in rows if r["sharp"][m] < thr]
print(f"split at the median of {m} ({thr:.0f}): "
      f"{len(sharp_rows)} sharper, {len(blur_rows)} blurrier")
print(f"{'alpha':>7} {'sharper half':>14} {'blurrier half':>15} {'all':>8}")
print("-" * 48)
for a in ALPHAS:
    hs = sum(fused_ok(r, a) for r in sharp_rows)
    hb = sum(fused_ok(r, a) for r in blur_rows)
    print(f"{a:>7.2f} {100*hs/max(1,len(sharp_rows)):>13.1f}% "
          f"{100*hb/max(1,len(blur_rows)):>14.1f}% {100*(hs+hb)/n:>7.1f}%")
print("If one alpha is at or near the best in BOTH columns, a switch has nothing")
print("to win: the two regimes do not actually want different weights.")

json.dump({"n": n, "heldout": results,
           "auc": {m: auc([r["sharp"][m] for r in rows], ok) for m in MEASURES}},
          open(os.path.join(OUT, "blur_routing.json"), "w"), indent=2)
