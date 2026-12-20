#!/usr/bin/env python3
"""
Comparison sheet: real crops, default renders and fitted renders, per domain.

The drift numbers say how far apart the distributions are; this says what that looks like.
Each tile is resized the way the model sees it (224x224), so a row that looks softer really
is softer to the network, not just smaller on screen.

  python preview_aug_match.py --domain webcam
  python preview_aug_match.py --domain webcam duel tournament --out-dir aug_profiles
"""
import argparse
import glob
import os
import random

import cv2
import numpy as np

import broadcast_aug
from aug_drift import canon

TILE = 160
LABELS = {"real": "REAL", "default": "DEFAULT", "fitted": "FITTED"}


def _row(imgs, n):
    tiles = [cv2.resize(canon(im), (TILE, TILE)) for im in imgs[:n]]
    while len(tiles) < n:
        tiles.append(np.zeros((TILE, TILE, 3), np.uint8))
    return np.hstack(tiles)


def _banner(text, w):
    b = np.full((26, w, 3), 32, np.uint8)
    cv2.putText(b, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
    return b


def sheet(domain, n, seed, card_db, bg_subset):
    broadcast_aug.set_bg_subset(bg_subset, seed=seed)
    from tune_broadcast_aug import real_paths
    rp = real_paths(domain)
    if not rp:
        raise SystemExit(f"no crops for {domain} — run build_crop_banks.py --domain {domain}")
    random.Random(seed).shuffle(rp)
    real = [im for im in (cv2.imread(p) for p in rp[:n]) if im is not None]

    prof_path = os.path.join(broadcast_aug.PROFILE_DIR, f"{domain}.json")
    has_prof = os.path.isfile(prof_path)
    defects = True
    if has_prof:
        import json
        defects = json.load(open(prof_path)).get("defects", True)

    scans = [im for im in (cv2.imread(p) for p in random.Random(seed + 1).sample(
        sorted(glob.glob(os.path.join(card_db, "*", "*.jpg"))), n)) if im is not None]

    rows = [("real", real)]
    random.seed(seed); np.random.seed(seed)
    rows.append(("default", [broadcast_aug.broadcast(im, defects=defects) for im in scans]))
    if has_prof:
        cfg = broadcast_aug.load_profile(prof_path)
        random.seed(seed); np.random.seed(seed)
        rows.append(("fitted", [broadcast_aug.broadcast(im, defects=defects, cfg=cfg)
                                for im in scans]))

    w = TILE * n
    out = []
    for name, imgs in rows:
        out.append(_banner(f"{domain}  {LABELS[name]}  (n={len(imgs)})", w))
        out.append(_row(imgs, n))
    return np.vstack(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", nargs="+", default=["webcam", "duel", "tournament"])
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bg-subset", type=int, default=300)
    ap.add_argument("--card-db", default="./cardDatabaseFull")
    ap.add_argument("--out-dir", default="aug_profiles")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    for d in a.domain:
        p = os.path.join(a.out_dir, f"preview_{d}.jpg")
        cv2.imwrite(p, sheet(d, a.n, a.seed, a.card_db, a.bg_subset))
        print(f"{p}")
