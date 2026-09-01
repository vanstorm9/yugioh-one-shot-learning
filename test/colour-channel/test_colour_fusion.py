#!/usr/bin/env python3
"""
Is colour a usable third channel alongside pose (DINOv2) and title (OCR)?

Three questions, in order:

  1. Which colour descriptor is robust to illuminant?  Measured by shifting
     brightness and hue on the SAME card and checking self-similarity. This is
     the "a given hue has a limited range once brightness is quotiented out"
     claim, tested directly.
  2. Does adding colour to DINOv2 help on REAL photographs?  Synthetic blur is
     not a valid test here: a blurred copy of the index image retrieves itself at
     100% from colour alone, because colour is 0.997 blur-invariant. That is
     self-retrieval, not recognition.
  3. Does a pose + colour + title weighting beat the shipped pipeline?

Usage:
  python test_colour_fusion.py
  python test_colour_fusion.py --robustness-only
"""

import os
import sys
import json
import time
import argparse
import subprocess

import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)
os.chdir(REPO)

import colour_descriptors as CD

ap = argparse.ArgumentParser()
ap.add_argument("--index", default="savedModels/dino_index.faiss")
ap.add_argument("--meta",  default="savedModels/dino_meta.json")
ap.add_argument("--robustness-only", action="store_true")
ap.add_argument("--cache", default=os.path.join(HERE, "results", "colour_db.npz"))
args = ap.parse_args()
os.makedirs(os.path.dirname(args.cache), exist_ok=True)


def card_key(folder):
    p = folder.split("-")
    while p and p[-1].isdigit():
        p.pop()
    return "-".join(p).lower()


def load_index(idx, meta):
    c = idx + ".npy"
    if not (os.path.exists(c) and os.path.getmtime(c) >= os.path.getmtime(idx)):
        subprocess.run([sys.executable, "-c",
            "import sys,numpy as np,faiss;i=faiss.read_index(sys.argv[1]);"
            "np.save(sys.argv[2],i.reconstruct_n(0,i.ntotal))", idx, c], check=True)
    V = np.load(c, mmap_mode="r")
    M = json.load(open(meta))
    seen, rows = set(), []
    for i, m in enumerate(M):
        if m["abs_path"] in seen:
            continue
        seen.add(m["abs_path"])
        rows.append(i)
    K = np.array([card_key(M[i]["card_name"]) for i in rows])
    _, f = np.unique(K, return_index=True)
    f = np.sort(f)
    sel = [rows[i] for i in f]
    return (np.asarray(V[sel], np.float32), K[f],
            [M[i]["abs_path"] for i in sel], [M[i]["card_name"] for i in sel])


# ---------------------------------------------------------------------------
# 1. Illuminant robustness on the same card
# ---------------------------------------------------------------------------
def shift_brightness(card, f):
    return np.clip(card.astype(np.float32) * f, 0, 255).astype(np.uint8)


def shift_hue(card, deg):
    hsv = cv2.cvtColor(card, cv2.COLOR_BGR2HSV).astype(np.int16)
    hsv[:, :, 0] = (hsv[:, :, 0] + deg // 2) % 180
    return cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)


def shift_warm(card, k):
    b = card.astype(np.float32)
    b[:, :, 2] *= k
    b[:, :, 0] /= k
    return np.clip(b, 0, 255).astype(np.uint8)


print("=== 1. self-similarity under illuminant change (same card) ===", flush=True)
sample = "cardDatabaseFull/BlueEyes-White-Dragon-0-89631139/896311390.jpg"
base = cv2.resize(cv2.imread(sample), (500, 730))
tests = [("bright x0.6", lambda c: shift_brightness(c, 0.6)),
         ("bright x1.5", lambda c: shift_brightness(c, 1.5)),
         ("warm 1.25",   lambda c: shift_warm(c, 1.25)),
         ("cool 0.8",    lambda c: shift_warm(c, 0.8)),
         ("hue +30",     lambda c: shift_hue(c, 30))]
hdr = f"{'descriptor':<14}" + "".join(f"{t:>13}" for t, _ in tests) + f"{'mean(illum)':>13}"
print(hdr)
print("-" * len(hdr))
robust = {}
for name, fn in CD.DESCRIPTORS.items():
    v0 = fn(base)
    vals = [float(v0 @ fn(f(base))) for _, f in tests]
    robust[name] = float(np.mean(vals[:4]))   # illuminant only, hue is identity change
    print(f"{name:<14}" + "".join(f"{v:>13.4f}" for v in vals)
          + f"{robust[name]:>13.4f}")
print("\n  hue +30 SHOULD drop: it is a different colour, not a different light.")
print("  A descriptor scoring high on both is simply insensitive to colour.")

if args.robustness_only:
    sys.exit(0)

# ---------------------------------------------------------------------------
# Build / load DB descriptors
# ---------------------------------------------------------------------------
U, K, P, N = load_index(args.index, args.meta)
print(f"\n{len(K)} cards in index", flush=True)

names = list(CD.DESCRIPTORS)
if os.path.exists(args.cache):
    z = np.load(args.cache, allow_pickle=True)
    DB = {n: z[n] for n in names}
    print(f"loaded colour cache {args.cache}", flush=True)
else:
    DB = {n: None for n in names}
    t0 = time.perf_counter()
    for i, p in enumerate(P):
        im = cv2.imread(p)
        if im is None:
            continue
        card = cv2.resize(im, (500, 730))
        for n, fn in CD.DESCRIPTORS.items():
            v = fn(card)
            if DB[n] is None:
                DB[n] = np.zeros((len(P), v.shape[0]), np.float32)
            DB[n][i] = v
        if (i + 1) % 3000 == 0:
            print(f"  {i+1}/{len(P)}  {time.perf_counter()-t0:.0f}s", flush=True)
    np.savez_compressed(args.cache, **DB)
    print(f"wrote {args.cache}", flush=True)

# ---------------------------------------------------------------------------
# 2/3. Real photographs
# ---------------------------------------------------------------------------
from yugioh_utils import DINOv2Extractor
ex = DINOv2Extractor(lora_checkpoint=None)

Q = {}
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
        t = np.where(K == gt)[0]
        if not len(t):
            continue
        card = cv2.resize(crop, (500, 730))
        rows.append({"t": int(t[0]), "dino": ex.extract_array(card),
                     "col": {n: fn(card) for n, fn in CD.DESCRIPTORS.items()}})
    Q[s] = rows
    print(f"{s}: {len(rows)} crops", flush=True)

ALPHAS = (1.0, 0.95, 0.9, 0.85, 0.8, 0.7, 0.5, 0.0)
print(f"\n=== 2. REAL photographs vs clean database: top-1 by fusion weight ===")
print("alpha = weight on DINOv2; 1.0 is the pose-only baseline\n")
for s, rows in Q.items():
    print(f"--- {s} ({len(rows)} crops) ---")
    print(f"{'descriptor':<14}" + "".join(f"{a:>8.2f}" for a in ALPHAS))
    print("-" * (14 + 8 * len(ALPHAS)))
    base_line = None
    for n in names:
        accs = []
        for a in ALPHAS:
            hit = 0
            for r in rows:
                sc = a * (U @ r["dino"]) + (1 - a) * (DB[n] @ r["col"][n])
                hit += int(np.argmax(sc)) == r["t"]
            accs.append(100 * hit / max(1, len(rows)))
        if base_line is None:
            base_line = accs[0]
        star = "  <- best" if max(accs) > base_line else ""
        print(f"{n:<14}" + "".join(f"{v:>7.1f}%" for v in accs) + star)
    print(f"  (pose-only baseline {base_line:.1f}%)\n")

json.dump({"robust": robust}, open(os.path.join(HERE, "results", "summary.json"), "w"),
          indent=2)
