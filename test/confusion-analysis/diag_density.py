#!/usr/bin/env python3
"""
Is the failure mode "a few specific look-alikes" or "the neighbourhood collapsed"?

Those two diagnoses call for opposite fixes.  Hard-negative mining only helps if
a small, stable set of cards sits just above the truth.  If instead hundreds of
unrelated cards are packed within noise distance, mining is futile — whichever
cards you push away, the next hundred take their place.

For every eval crop we measure:
  truth_sim     cosine similarity to the best row of the true card
  top1_gap      (best wrong card) - (true card);  >0 means a wrong answer
  within_.02    how many DISTINCT cards score within 0.02 above the truth
  within_.05    same, within 0.05
  spread        best_wrong - 100th_best; how tightly the top is packed

Usage:
  python diag_density.py
  python diag_density.py --sets eval_video
"""

# Allow running from this subdirectory: resolve everything against the repo root.
import os as _os, sys as _sys
_REPO = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
_sys.path.insert(0, _REPO)
_os.chdir(_REPO)

import os
import json
import argparse
from collections import defaultdict

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--sets",  nargs="+", default=["eval_video", "eval_real"])
ap.add_argument("--index", default="savedModels/dino_index.faiss")
ap.add_argument("--meta",  default="savedModels/dino_meta.json")
args = ap.parse_args()


def load_vectors(index_path):
    cache = index_path + ".npy"
    if not (os.path.exists(cache)
            and os.path.getmtime(cache) >= os.path.getmtime(index_path)):
        import subprocess, sys
        subprocess.run(
            [sys.executable, "-c",
             "import sys, numpy as np, faiss;"
             "idx = faiss.read_index(sys.argv[1]);"
             "np.save(sys.argv[2], idx.reconstruct_n(0, idx.ntotal))",
             index_path, cache], check=True)
    return np.load(cache, mmap_mode="r")


VEC = load_vectors(args.index)
meta = json.load(open(args.meta))
names = [m["card_name"] for m in meta]


def base_of(folder):
    p = folder.split("-")
    while p and p[-1].isdigit():
        p.pop()
    return "-".join(p).lower()


bases = np.array([base_of(n) for n in names])

import cv2
from yugioh_utils import DINOv2Extractor

extractor = DINOv2Extractor()

print(f"{'set':<11} {'crop':<26} {'blur':>6} {'truth':>6} {'gap':>7} "
      f"{'w/.02':>6} {'w/.05':>6} {'spread':>7}")
print("-" * 82)

agg = defaultdict(list)
for s in args.sets:
    mp = os.path.join(s, "manifest.json")
    if not os.path.exists(mp):
        continue
    for m in json.load(open(mp)):
        gt = base_of(m["label"] + "-0-0")
        rows = np.where(bases == gt)[0]
        if len(rows) == 0:
            continue
        img = cv2.imread(os.path.join(s, "crops", m["file"]))
        if img is None:
            continue
        blur = cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
                             cv2.CV_64F).var()
        sims = VEC @ extractor.extract_array(img)
        t = float(sims[rows].max())

        wrong_mask = bases != gt
        wsims = sims[wrong_mask]
        wbases = bases[wrong_mask]
        best_wrong = float(wsims.max())

        w02 = len(np.unique(wbases[(wsims > t) & (wsims <= t + 0.02)]))
        w05 = len(np.unique(wbases[(wsims > t) & (wsims <= t + 0.05)]))
        top100 = np.sort(wsims)[-100]
        spread = best_wrong - float(top100)

        row = dict(set=s, blur=blur, truth=t, gap=best_wrong - t,
                   w02=w02, w05=w05, spread=spread)
        agg[s].append(row)
        print(f"{s:<11} {m['file']:<26} {blur:>6.0f} {t:>6.3f} "
              f"{row['gap']:>+7.3f} {w02:>6} {w05:>6} {spread:>7.3f}")

print("\n" + "=" * 82)
print(f"{'set':<11} {'n':>4} {'blur':>7} {'truth':>7} {'gap':>8} "
      f"{'w/.02':>7} {'w/.05':>7} {'spread':>8}")
print("-" * 82)
for s, rows in agg.items():
    f = lambda k: np.median([r[k] for r in rows])
    print(f"{s:<11} {len(rows):>4} {f('blur'):>7.0f} {f('truth'):>7.3f} "
          f"{f('gap'):>+8.3f} {f('w02'):>7.0f} {f('w05'):>7.0f} {f('spread'):>8.3f}")

print("""
Reading this:
  gap    > 0  the top-1 answer is wrong; magnitude is how far wrong
  w/.02       distinct cards squeezed into a 0.02 band above the truth.
              Single digits => a few real look-alikes, minable.
              Hundreds     => the neighbourhood collapsed; mining cannot fix it.
  spread      gap between the best wrong card and the 100th. Near zero means the
              whole top-100 is effectively tied.""")
