#!/usr/bin/env python3
"""
Separates "the disc's colour did not survive" from "the disc was never found".

test_attribute_signal.py read 0/16 attributes on eval_video using a fixed
fractional box on an axis-aligned YOLO crop.  That conflates two failures.  Here
the card is perspective-rectified to a canonical 813x1185 first, so the disc box
lands on the disc by construction, and the same clean-fitted centroids read it
again.  If accuracy jumps, the signal survived and localisation was the problem.

Ceiling row: the disc located by hand-checked circle detection, i.e. the best any
localiser could do on this footage.

Usage:
  python test_rectified_disc.py
  python test_rectified_disc.py --dump   # write montages to results/
"""

import os
import sys
import json
import glob
import argparse
import collections

import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
os.chdir(REPO)
sys.path.insert(0, HERE)

ap = argparse.ArgumentParser()
ap.add_argument("--dump", action="store_true")
ap.add_argument("--per-attr", type=int, default=400)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

# test_attribute_signal parses argv at import time, so hand it its own flags
_argv, sys.argv = sys.argv, [sys.argv[0], "--per-attr", str(args.per_attr),
                             "--seed", str(args.seed)]
from test_attribute_signal import (  # noqa: E402
    ATTRS, DISC, disc_feature, NearestCentroid, build_database, cardinfo, sanitize)
sys.argv = _argv

CANON = (813, 1185)   # the cardDatabaseFull scan geometry the centroids were fitted on
RESULTS = os.path.join(HERE, "results")


def order_quad(pts):
    """TL, TR, BR, BL by angle about the centroid."""
    pts = np.asarray(pts, np.float32).reshape(-1, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]
    start = np.argmin(pts.sum(axis=1))      # top-left has the smallest x+y
    return np.roll(pts, -start, axis=0)


def find_card_quad(img):
    """
    Largest bright quadrilateral.  Blurry footage kills Canny, so this thresholds
    on saturation-free luminance instead: the card face is brighter and flatter
    than the hand and background in this footage.
    """
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (7, 7), 0)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cs, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.25 * img.shape[0] * img.shape[1]:
        return None
    peri = cv2.arcLength(c, True)
    for eps in (0.02, 0.03, 0.05, 0.08):
        ap_ = cv2.approxPolyDP(c, eps * peri, True)
        if len(ap_) == 4:
            return order_quad(ap_)
    return order_quad(cv2.boxPoints(cv2.minAreaRect(c)))   # fall back to a rotated rect


def rectify(img):
    q = find_card_quad(img)
    if q is None:
        return None, None
    w, h = CANON
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    M = cv2.getPerspectiveTransform(q.astype(np.float32), dst)
    return cv2.warpPerspective(img, M, (w, h)), q


def find_disc(card):
    """
    Hough circle inside the top-right quadrant of a rectified card, which is the
    localiser you would actually build.  Radius prior comes from the scan
    geometry: the disc is ~0.055 of card width.
    """
    h, w = card.shape[:2]
    y0, y1 = 0, int(0.18 * h)
    x0, x1 = int(0.72 * w), w
    roi = cv2.cvtColor(card[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    roi = cv2.GaussianBlur(roi, (5, 5), 0)
    r = 0.055 * w
    cir = cv2.HoughCircles(roi, cv2.HOUGH_GRADIENT, dp=1, minDist=int(r),
                           param1=100, param2=20,
                           minRadius=int(0.7 * r), maxRadius=int(1.4 * r))
    if cir is None:
        return None
    cx, cy, rr = cir[0][0]
    return (int(x0 + cx), int(y0 + cy), int(rr))


def disc_from_circle(card, c):
    cx, cy, r = c
    h, w = card.shape[:2]
    y0, y1 = max(0, cy - r), min(h, cy + r)
    x0, x1 = max(0, cx - r), min(w, cx + r)
    patch = card[y0:y1, x0:x1]
    if patch.size == 0:
        return None
    # disc_feature() expects a whole card and slices DISC out of it, so paste the
    # patch into a canvas at exactly the DISC location
    canvas = np.zeros((CANON[1], CANON[0], 3), np.uint8)
    ty0, ty1 = int(DISC[0] * CANON[1]), int(DISC[1] * CANON[1])
    tx0, tx1 = int(DISC[2] * CANON[0]), int(DISC[3] * CANON[0])
    canvas[ty0:ty1, tx0:tx1] = cv2.resize(patch, (tx1 - tx0, ty1 - ty0))
    return disc_feature(canvas)


if __name__ == "__main__":
    cards = cardinfo()
    attr_of = {sanitize(c["name"]).lower(): str(c.get("attribute", "(none)")) for c in cards}

    print("fitting centroids on clean scans ...")
    X, y, _ = build_database(cards)
    clf = NearestCentroid().fit(X, y)

    for setname, mpath, cdir in [("eval_video", "eval_video/manifest.json", "eval_video/crops"),
                                 ("eval_real", "eval_real/manifest.json", "eval_real/crops")]:
        rows = json.load(open(mpath))
        tally = collections.Counter()
        print(f"\n{'='*78}\n{setname}\n{'='*78}")
        print(f"  {'file':28s} {'blur':>8s} {'truth':6s} {'raw box':>8s} "
              f"{'rectified':>10s} {'+hough':>8s}")
        for r in rows:
            truth = attr_of.get(r["label"].lower())
            if truth not in ATTRS:
                continue
            img = cv2.imread(os.path.join(cdir, r["file"]))
            if img is None:
                continue

            def pred(feat):
                if feat is None:
                    return "-"
                return ATTRS[int(clf.predict(feat[None, :])[0])]

            p_raw = pred(disc_feature(img))
            rect, quad = rectify(img)
            p_rect = pred(disc_feature(rect)) if rect is not None else "-"
            circ = find_disc(rect) if rect is not None else None
            p_hough = pred(disc_from_circle(rect, circ)) if circ else "-"

            for k, p in [("raw", p_raw), ("rect", p_rect), ("hough", p_hough)]:
                tally[k, "n"] += 1
                tally[k, "ok"] += (p == truth)
                tally[k, "found"] += (p != "-")
            print(f"  {r['file']:28s} {r.get('blur', 0):8.1f} {truth:6s} "
                  f"{p_raw:>8s} {p_rect:>10s} {p_hough:>8s}")

            if args.dump and rect is not None:
                vis = rect.copy()
                h, w = vis.shape[:2]
                cv2.rectangle(vis, (int(DISC[2]*w), int(DISC[0]*h)),
                              (int(DISC[3]*w), int(DISC[1]*h)), (0, 0, 255), 3)
                if circ:
                    cv2.circle(vis, circ[:2], circ[2], (0, 255, 0), 3)
                cv2.imwrite(os.path.join(RESULTS, f"rect_{r['file']}"), vis)

        print(f"\n  {'stage':10s} {'localised':>10s} {'correct':>10s}")
        for k in ("raw", "rect", "hough"):
            n = tally[k, "n"]
            print(f"  {k:10s} {tally[k,'found']:>4d}/{n:<5d} "
                  f"{tally[k,'ok']:>4d}/{n:<5d} ({tally[k,'ok']/max(1,n):5.1%})")
