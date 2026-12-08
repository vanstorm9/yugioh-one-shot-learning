#!/usr/bin/env python3
"""
Oracle test: did the disc's COLOUR survive, or was the disc never FOUND?

Both earlier tests confound the two.  The fixed fractional box lands off a tilted
card; my Otsu rectifier fails outright on the blurry footage and, worse, injects
~2% of geometry error on the sharp set, which is enough to drop eval_real from
86.7% to 26.7% -- itself a demonstration of how unforgiving a 0.91%-area target
is, but not an answer.

So: exhaustively slide a disc-sized window over the top-right region of each crop
at several scales and ask two questions.

  BEST CASE  -- does ANY window read the correct attribute?  If no window does,
                the colour genuinely did not survive, and no localiser can help.
  FINDABLE   -- what fraction of windows read it correctly?  This is how much
                slack a real localiser would have.  A signal that only one window
                in 500 recovers is not usable even though the oracle says yes.

Usage:
  python test_disc_oracle.py
"""

import os
import sys
import json
import argparse
import collections

import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
os.chdir(REPO)
sys.path.insert(0, HERE)

ap = argparse.ArgumentParser()
ap.add_argument("--per-attr", type=int, default=400)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--stride", type=float, default=0.006, help="window step, card fractions")
args = ap.parse_args()

_argv, sys.argv = sys.argv, [sys.argv[0], "--per-attr", str(args.per_attr),
                             "--seed", str(args.seed)]
from test_attribute_signal import (  # noqa: E402
    ATTRS, DISC, disc_feature, NearestCentroid, build_database, cardinfo, sanitize)
sys.argv = _argv

RESULTS = os.path.join(HERE, "results")

# The disc is 0.070 of card height by 0.130 of card width in the scan geometry.
DISC_H, DISC_W = DISC[1] - DISC[0], DISC[3] - DISC[2]
# Search the whole top-right region, generously: any plausible card pose puts the
# disc somewhere in here.
SEARCH = (0.00, 0.30, 0.55, 1.00)   # y0, y1, x0, x1 as crop fractions
SCALES = (0.7, 0.85, 1.0, 1.2, 1.45)


def feature_from_patch(patch):
    """disc_feature slices DISC out of a whole card, so paste the patch there."""
    if patch.size == 0 or min(patch.shape[:2]) < 4:
        return None
    H, W = 1185, 813
    canvas = np.zeros((H, W, 3), np.uint8)
    ty0, ty1 = int(DISC[0] * H), int(DISC[1] * H)
    tx0, tx1 = int(DISC[2] * W), int(DISC[3] * W)
    canvas[ty0:ty1, tx0:tx1] = cv2.resize(patch, (tx1 - tx0, ty1 - ty0))
    return disc_feature(canvas)


def sweep(img, clf, truth_idx):
    h, w = img.shape[:2]
    feats, boxes = [], []
    for s in SCALES:
        ph, pw = int(DISC_H * h * s), int(DISC_W * w * s)
        if ph < 4 or pw < 4:
            continue
        step_y, step_x = max(2, int(args.stride * h)), max(2, int(args.stride * w))
        for y in range(int(SEARCH[0] * h), max(1, int(SEARCH[1] * h) - ph), step_y):
            for x in range(int(SEARCH[2] * w), max(1, int(SEARCH[3] * w) - pw), step_x):
                f = feature_from_patch(img[y:y + ph, x:x + pw])
                if f is not None:
                    feats.append(f)
                    boxes.append((x, y, pw, ph))
    if not feats:
        return 0, 0, None, None
    P = clf.predict(np.array(feats, np.float32))
    hit = P == truth_idx
    best = boxes[int(np.argmax(hit))] if hit.any() else None
    return int(hit.sum()), len(P), best, collections.Counter(
        ATTRS[p] for p in P).most_common(3)


if __name__ == "__main__":
    cards = cardinfo()
    attr_of = {sanitize(c["name"]).lower(): str(c.get("attribute", "(none)")) for c in cards}
    print("fitting centroids on clean scans ...")
    X, y, _ = build_database(cards)
    clf = NearestCentroid().fit(X, y)

    out = {}
    for setname, mpath, cdir in [("eval_video", "eval_video/manifest.json", "eval_video/crops"),
                                 ("eval_real", "eval_real/manifest.json", "eval_real/crops")]:
        rows = json.load(open(mpath))
        print(f"\n{'='*82}\n{setname}: oracle sweep over the top-right region\n{'='*82}")
        print(f"  {'file':28s} {'blur':>8s} {'truth':6s} {'windows':>8s} "
              f"{'correct':>9s} {'findable':>9s}  dominant reads")
        n_any = n_tot = 0
        for r in rows:
            truth = attr_of.get(r["label"].lower())
            if truth not in ATTRS:
                continue
            img = cv2.imread(os.path.join(cdir, r["file"]))
            if img is None:
                continue
            ok, tot, best, dom = sweep(img, clf, ATTRS.index(truth))
            n_tot += 1
            n_any += ok > 0
            doms = " ".join(f"{k}:{v}" for k, v in (dom or []))
            print(f"  {r['file']:28s} {r.get('blur',0):8.1f} {truth:6s} {tot:8d} "
                  f"{ok:9d} {ok/max(1,tot):9.1%}  {doms}")
        print(f"\n  BEST CASE: {n_any}/{n_tot} crops have at least one window that "
              f"reads the true attribute ({n_any/max(1,n_tot):.1%})")
        out[setname] = dict(any_window=n_any, n=n_tot)

    p = os.path.join(RESULTS, "oracle.json")
    json.dump(out, open(p, "w"), indent=2)
    print(f"\nwrote {p}")
