#!/usr/bin/env python3
"""
TEST 1 — Is there a usable gate signal at all?

A quality gate is only worth building if some inference-time signal separates
correct predictions from wrong ones.  This test scores every candidate signal by
ROC AUC over the labelled eval crops:

  AUC 0.50  the signal is useless — gating on it just throws away random work
  AUC 0.70+ usable
  AUC 0.90+ strong

We already gate on similarity (`--min-score 0.70`), so the bar for a sharpness
signal is not "better than nothing" but "adds something similarity does not".
The last section therefore checks sharpness AUC *within* the crops that already
pass the similarity gate.

Usage:
  python test1_signal_separability.py
"""

import os
import sys
import json

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

vec, names, bases = C.load_index()
index_bases = set(bases.tolist())
crops = [c for c in C.load_eval_crops() if c[3] in index_bases]
print(f"index: {vec.shape[0]} vectors, {len(set(bases))} cards")
print(f"crops: {len(crops)} labelled and present in the index\n")

import cv2
extractor = C.get_extractor()

rows = []
for setname, fname, path, gt in crops:
    bgr = cv2.imread(path)
    if bgr is None:
        continue
    sig, pred, ok, top = C.evaluate_crop(bgr, gt, vec, bases, extractor)
    sig.update(set=setname, file=fname, truth=gt, pred=pred, correct=bool(ok))
    rows.append(sig)

json.dump(rows, open(os.path.join(OUT, "test1_per_crop.json"), "w"), indent=2)

n_ok = sum(r["correct"] for r in rows)
print(f"baseline accuracy (no gate): {n_ok}/{len(rows)} = {100*n_ok/len(rows):.1f}%\n")

SIGNALS = ["sim", "margin", "margin_rel", "lap", "lap_norm", "ten",
           "area", "minside", "brightness", "contrast"]
labels = [r["correct"] for r in rows]

print("=== ROC AUC of each candidate gate signal (all crops) ===")
print(f"{'signal':<12} {'AUC':>6}   {'mean(correct)':>14} {'mean(wrong)':>12}")
print("-" * 50)
aucs = {}
for s in SIGNALS:
    v = [r[s] for r in rows]
    a = C.auc(v, labels)
    aucs[s] = a
    mc = np.mean([x for x, l in zip(v, labels) if l])
    mw = np.mean([x for x, l in zip(v, labels) if not l])
    print(f"{s:<12} {a:>6.3f}   {mc:>14.3f} {mw:>12.3f}")

print("\nranked:")
for s, a in sorted(aucs.items(), key=lambda kv: -kv[1]):
    bar = "#" * int(max(0, (a - 0.5)) * 60)
    print(f"  {s:<12} {a:>6.3f} {bar}")

# ---------------------------------------------------------------------------
# Does sharpness add anything on top of the similarity gate we already ship?
# ---------------------------------------------------------------------------
print("\n=== Conditional: crops that already pass sim >= 0.70 ===")
passed = [r for r in rows if r["sim"] >= 0.70]
if len(passed) >= 4 and len(set(r["correct"] for r in passed)) == 2:
    pl = [r["correct"] for r in passed]
    print(f"{len(passed)} crops pass, of which {sum(pl)} correct "
          f"({100*sum(pl)/len(passed):.1f}%)")
    print(f"{'signal':<12} {'AUC':>6}")
    print("-" * 20)
    for s in ["lap", "lap_norm", "ten", "minside", "margin"]:
        print(f"{s:<12} {C.auc([r[s] for r in passed], pl):>6.3f}")
else:
    print(f"{len(passed)} crops pass the similarity gate; "
          f"{'all same class — AUC undefined' if len(passed) else 'none'}")

# Per-set view: the two sets have very different capture quality
print("\n=== Per-set summary ===")
print(f"{'set':<12} {'n':>4} {'acc':>7} {'lap med':>9} {'sim med':>8}")
print("-" * 44)
for s in sorted({r["set"] for r in rows}):
    sub = [r for r in rows if r["set"] == s]
    print(f"{s:<12} {len(sub):>4} "
          f"{100*sum(x['correct'] for x in sub)/len(sub):>6.1f}% "
          f"{np.median([x['lap'] for x in sub]):>9.0f} "
          f"{np.median([x['sim'] for x in sub]):>8.3f}")

best = max(aucs, key=lambda k: aucs[k])
print(f"\nVERDICT: best single signal is '{best}' (AUC {aucs[best]:.3f}).")
print("A gate is worth building only if some signal clears ~0.70 AND still")
print("separates within the crops that already pass the similarity threshold.")
print(f"\nwrote {os.path.join(OUT, 'test1_per_crop.json')}")
