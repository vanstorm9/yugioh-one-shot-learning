#!/usr/bin/env python3
"""
TEST 2 — Controlled degradation, and threshold calibration.

Test 1's headline (margin AUC 0.995) is confounded: eval_real crops are both
sharp AND correct while eval_video crops are both blurry AND wrong, so any
signal correlated with capture quality looks predictive.  This test removes the
confound by taking crops that are currently correct and degrading only ONE
variable at a time, so the same card is tracked from correct to wrong.

Degradations, each applied at increasing strength:
  blur       Gaussian defocus (sigma)
  downscale  shrink then restore size — loses real detail, mimics distance
  jpeg       compression artefacts
  glare      additive specular highlight

For each level we report accuracy plus the mean gate signals.  A good gate
signal must fall as accuracy falls; one that stays flat cannot protect us.

The final section calibrates a threshold: over all degraded samples pooled, what
precision and coverage does each margin cut-off give?

Usage:
  python test2_controlled_degradation.py
  python test2_controlled_degradation.py --per-card 12
"""

import os
import sys
import json
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--per-card", type=int, default=0,
                help="Cap source crops (0 = use all correct ones)")
args = ap.parse_args()

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

import cv2

vec, names, bases = C.load_index()
index_bases = set(bases.tolist())
extractor = C.get_extractor()

# Source pool: crops that are correct undegraded — only those can degrade INTO
# being wrong, which is the transition we want to observe.
pool = []
for setname, fname, path, gt in C.load_eval_crops():
    if gt not in index_bases:
        continue
    bgr = cv2.imread(path)
    if bgr is None:
        continue
    _, _, ok, _ = C.evaluate_crop(bgr, gt, vec, bases, extractor)
    if ok:
        pool.append((setname, fname, bgr, gt))
if args.per_card:
    pool = pool[:args.per_card]
print(f"source pool: {len(pool)} crops correct when undegraded\n")


# --- degradations -----------------------------------------------------------
def deg_blur(bgr, s):
    if s <= 0:
        return bgr
    k = int(s * 4) * 2 + 1
    return cv2.GaussianBlur(bgr, (k, k), s)


def deg_downscale(bgr, f):
    if f <= 1.0:
        return bgr
    h, w = bgr.shape[:2]
    small = cv2.resize(bgr, (max(8, int(w / f)), max(8, int(h / f))),
                       interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def deg_jpeg(bgr, q):
    if q >= 100:
        return bgr
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else bgr


def deg_glare(bgr, a):
    if a <= 0:
        return bgr
    h, w = bgr.shape[:2]
    m = np.zeros((h, w), np.float32)
    cv2.ellipse(m, (w // 2, h // 3), (w // 3, h // 4), 20, 0, 360, 1.0, -1)
    m = cv2.GaussianBlur(m, (0, 0), max(h, w) / 12.0) * a
    return np.clip(bgr.astype(np.float32) + m[:, :, None] * 255, 0, 255).astype(np.uint8)


LADDERS = [
    ("blur",      deg_blur,      [0, 1, 2, 3, 4, 6, 8, 11]),
    ("downscale", deg_downscale, [1.0, 1.5, 2, 3, 4, 6, 8, 12]),
    ("jpeg",      deg_jpeg,      [100, 60, 40, 25, 15, 10, 7, 5]),
    ("glare",     deg_glare,     [0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0]),
]

records = []
for dname, dfn, levels in LADDERS:
    print(f"=== {dname} ===")
    print(f"{'level':>8} {'acc':>7} {'sim':>7} {'margin':>8} {'lap':>9} {'ten':>10}")
    print("-" * 54)
    for lv in levels:
        accs, sims, mars, laps, tens = [], [], [], [], []
        for setname, fname, bgr, gt in pool:
            d = dfn(bgr, lv)
            sig, pred, ok, top = C.evaluate_crop(d, gt, vec, bases, extractor)
            accs.append(ok); sims.append(sig["sim"]); mars.append(sig["margin"])
            laps.append(sig["lap"]); tens.append(sig["ten"])
            records.append({"deg": dname, "level": float(lv), "set": setname,
                            "file": fname, "truth": gt, "pred": pred,
                            "correct": bool(ok), "sim": sig["sim"],
                            "margin": sig["margin"], "lap": sig["lap"],
                            "ten": sig["ten"]})
        print(f"{lv:>8} {100*np.mean(accs):>6.1f}% {np.mean(sims):>7.3f} "
              f"{np.mean(mars):>8.4f} {np.mean(laps):>9.0f} {np.mean(tens):>10.0f}")
    print()

json.dump(records, open(os.path.join(OUT, "test2_degradation.json"), "w"), indent=2)

# ---------------------------------------------------------------------------
# Do the signals actually track correctness under controlled degradation?
# ---------------------------------------------------------------------------
lab = [r["correct"] for r in records]
print("=== AUC under controlled degradation (confound removed) ===")
print(f"{len(records)} samples, {sum(lab)} correct ({100*np.mean(lab):.1f}%)")
print(f"{'signal':<10} {'AUC':>6}")
print("-" * 18)
aucs = {}
for s in ["margin", "sim", "lap", "ten"]:
    aucs[s] = C.auc([r[s] for r in records], lab)
    print(f"{s:<10} {aucs[s]:>6.3f}")

# ---------------------------------------------------------------------------
# Threshold calibration — precision/coverage trade-off
# ---------------------------------------------------------------------------
def curve(signal):
    vals = np.array([r[signal] for r in records])
    lb = np.array(lab, bool)
    print(f"\n=== operating curve on '{signal}' ===")
    print(f"{'thresh':>8} {'shown':>7} {'coverage':>9} {'correct':>8} {'precision':>10}")
    print("-" * 48)
    best = None
    for th in np.quantile(vals, np.linspace(0.0, 0.95, 20)):
        sel = vals >= th
        if sel.sum() == 0:
            continue
        prec = lb[sel].mean()
        cov = sel.mean()
        print(f"{th:>8.4f} {sel.sum():>7} {100*cov:>8.1f}% "
              f"{int(lb[sel].sum()):>8} {100*prec:>9.1f}%")
        if prec >= 0.90 and (best is None or cov > best[2]):
            best = (th, prec, cov)
    if best:
        print(f"\n  -> smallest cut-off reaching 90% precision: {signal} >= {best[0]:.4f}"
              f"  (precision {100*best[1]:.1f}%, keeps {100*best[2]:.1f}% of samples)")
    else:
        print(f"\n  -> no cut-off on '{signal}' reaches 90% precision")
    return best


best_sig = max(aucs, key=lambda k: aucs[k])
picked = {s: curve(s) for s in ["margin", "sim"]}

print(f"\nVERDICT: strongest signal under controlled degradation is "
      f"'{best_sig}' (AUC {aucs[best_sig]:.3f}).")
for s, b in picked.items():
    if b:
        print(f"  {s}: gate at >= {b[0]:.4f} -> {100*b[1]:.0f}% precision, "
              f"{100*b[2]:.0f}% coverage")
print(f"\nwrote {os.path.join(OUT, 'test2_degradation.json')}")
