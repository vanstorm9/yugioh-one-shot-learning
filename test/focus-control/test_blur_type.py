#!/usr/bin/env python3
"""
Is the blur in our footage DEFOCUS or MOTION? They need opposite fixes.

Autofocus can only help with defocus blur. If the crops are smeared by hand or
camera movement instead, the fix is a shorter exposure (more light or higher gain),
and driving the lens would achieve nothing. Worth knowing before building a focus
controller.

The two are distinguishable by direction. Defocus attenuates all orientations
equally -- it is isotropic. Motion attenuates sharply perpendicular to the
direction of travel and barely along it, so directional gradient energy varies a
lot with angle.

The confound is that card artwork is itself anisotropic: text lines, borders and
level stars all favour particular orientations, so a sharp card already shows
angular variation. The control is therefore per-card and sharpness-matched:

  for each query crop, take that same card's clean database image, blur it
  ISOTROPICALLY until its Laplacian variance matches the query's, and measure the
  anisotropy of that. This is the "if this blur were pure defocus" null. Query
  anisotropy well above the null means directional smear on top of defocus.

Also reports how far the crops sit below the sharpness title_ocr needs, since
that is the concrete prize: Tesseract abstains below a strip sharpness of ~10 and
is near-perfect above it.

Usage:
  python test_blur_type.py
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
ap.add_argument("--meta", default="savedModels/dino_meta.json")
ap.add_argument("--angles", type=int, default=12)
args = ap.parse_args()

OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

TITLE = (0.038, 0.108, 0.050, 0.840)      # same strip title_ocr.py reads
MIN_STRIP_SHARPNESS = 5.0                  # title_ocr.py: below this it abstains
OCR_WORKING_SHARPNESS = 9.7                # every trusted decode came from >= this


def card_key(folder):
    p = folder.split("-")
    while p and p[-1].isdigit():
        p.pop()
    return "-".join(p).lower()


def lapvar(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def strip_sharpness(card):
    h, w = card.shape[:2]
    return lapvar(card[int(TITLE[0] * h):int(TITLE[1] * h),
                       int(TITLE[2] * w):int(TITLE[3] * w)])


def anisotropy(img, n_angles):
    """
    max/min of directional gradient energy over orientations.

    1.0 means energy is identical in every direction (isotropic). Motion blur
    leaves energy along the direction of travel and removes it across, so the
    ratio climbs.
    """
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) if img.ndim == 3 \
        else img.astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 0.8)      # suppress sensor noise, keep structure
    ix = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    iy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    energies = []
    for k in range(n_angles):
        th = np.pi * k / n_angles
        d = ix * np.cos(th) + iy * np.sin(th)
        energies.append(float(np.mean(d * d)))
    lo, hi = min(energies), max(energies)
    return hi / max(1e-9, lo), energies


def match_sharpness(clean, target_lv, tol=0.02):
    """Isotropically blur `clean` until its Laplacian variance hits target_lv."""
    if lapvar(clean) <= target_lv:
        return clean, 0.0
    lo, hi = 0.0, 12.0
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        cur = lapvar(cv2.GaussianBlur(clean, (0, 0), max(1e-3, mid)))
        if abs(cur - target_lv) / max(1e-9, target_lv) < tol:
            break
        if cur > target_lv:
            lo = mid
        else:
            hi = mid
    return cv2.GaussianBlur(clean, (0, 0), max(1e-3, mid)), mid


# Map card key -> a clean database image
meta = json.load(open(args.meta))
db_path = {}
for m in meta:
    k = card_key(m["card_name"])
    db_path.setdefault(k, m["abs_path"])
print(f"{len(db_path)} cards in the database")

rows = []
for s in ("eval_real", "eval_video"):
    mp = os.path.join(s, "manifest.json")
    if not os.path.exists(mp):
        continue
    for m in json.load(open(mp)):
        crop = cv2.imread(os.path.join(s, "crops", m["file"]))
        k = card_key(m["label"] + "-0-0")
        if crop is None or k not in db_path:
            continue
        clean = cv2.imread(db_path[k])
        if clean is None:
            continue
        card = cv2.resize(crop, (500, 730))
        clean = cv2.resize(clean, (500, 730))
        lv = lapvar(card)
        null, sigma = match_sharpness(clean, lv)
        aq, _ = anisotropy(card, args.angles)
        an, _ = anisotropy(null, args.angles)
        rows.append({"set": s, "label": m["label"], "lapvar": lv,
                     "strip": strip_sharpness(card),
                     "aniso": aq, "aniso_null": an, "ratio": aq / max(1e-9, an),
                     "sigma_equiv": sigma})

n = len(rows)
print(f"{n} crops with a database counterpart\n")

print("=== blur type: query anisotropy vs a sharpness-matched DEFOCUS null ===")
print("ratio ~1.0 = the blur is as isotropic as pure defocus")
print("ratio >1.3 = directional smear beyond defocus, i.e. motion\n")
print(f"{'set':<12} {'n':>3} {'median lapvar':>14} {'median aniso':>13} "
      f"{'null aniso':>11} {'median ratio':>13} {'motion-dominated':>17}")
print("-" * 88)
for s in ("eval_real", "eval_video"):
    g = [r for r in rows if r["set"] == s]
    if not g:
        continue
    mot = sum(1 for r in g if r["ratio"] > 1.3)
    print(f"{s:<12} {len(g):>3} {np.median([r['lapvar'] for r in g]):>14.1f} "
          f"{np.median([r['aniso'] for r in g]):>13.2f} "
          f"{np.median([r['aniso_null'] for r in g]):>11.2f} "
          f"{np.median([r['ratio'] for r in g]):>13.2f} "
          f"{f'{mot}/{len(g)}':>17}")

print("\n=== equivalent defocus: how much isotropic blur reproduces each crop ===")
print("sigma is on the 500x730 working card, so it is comparable across crops.")
for s in ("eval_real", "eval_video"):
    g = [r for r in rows if r["set"] == s]
    if not g:
        continue
    sig = [r["sigma_equiv"] for r in g]
    print(f"  {s:<12} median sigma {np.median(sig):>5.2f}   "
          f"p90 {np.percentile(sig, 90):>5.2f}   "
          f"already sharp (sigma 0): {sum(1 for v in sig if v <= 0.01)}/{len(g)}")

print("\n=== the prize: how many crops are below what title OCR needs ===")
print(f"title_ocr abstains below strip sharpness {MIN_STRIP_SHARPNESS}; "
      f"every trusted decode came from >= {OCR_WORKING_SHARPNESS}")
for s in ("eval_real", "eval_video"):
    g = [r for r in rows if r["set"] == s]
    if not g:
        continue
    below_abstain = sum(1 for r in g if r["strip"] < MIN_STRIP_SHARPNESS)
    below_work = sum(1 for r in g if r["strip"] < OCR_WORKING_SHARPNESS)
    print(f"  {s:<12} median strip {np.median([r['strip'] for r in g]):>8.1f}   "
          f"below abstain {below_abstain}/{len(g)}   "
          f"below working {below_work}/{len(g)}")

print("\n=== worst crops, most directional first ===")
print(f"{'set':<12} {'label':<32} {'lapvar':>9} {'strip':>8} {'ratio':>7}")
print("-" * 72)
for r in sorted(rows, key=lambda r: -r["ratio"])[:10]:
    print(f"{r['set']:<12} {r['label'][:32]:<32} {r['lapvar']:>9.1f} "
          f"{r['strip']:>8.1f} {r['ratio']:>7.2f}")

json.dump(rows, open(os.path.join(OUT, "blur_type.json"), "w"), indent=2)
print(f"\nwrote {os.path.join(OUT, 'blur_type.json')}")
