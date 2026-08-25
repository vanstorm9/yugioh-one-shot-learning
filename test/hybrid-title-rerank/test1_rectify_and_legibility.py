#!/usr/bin/env python3
"""
TEST 1 — Can we even get a legible title strip out of a real crop?

The whole hybrid idea rests on two assumptions. This test checks both before we
build anything on them.

  1. Rectification works.  In real footage the card is rotated inside its
     axis-aligned YOLO box, so a fixed fractional crop would slice the wrong
     pixels.  We need to warp the card upright first.
  2. The title survives.  Database scans give a ~617x82 name strip, but a video
     crop gives far less, and blur may have destroyed the glyphs entirely.

Outputs a visual montage so the strips can be judged by eye — a sharpness number
alone cannot tell you whether text is readable.

Usage:
  python test1_rectify_and_legibility.py
"""

import os
import sys
import json
from collections import Counter

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_title as T

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

crops = T.load_eval()
print(f"{len(crops)} eval crops\n")

rows = []
methods = Counter()
for setname, fname, path, gt in crops:
    bgr = cv2.imread(path)
    if bgr is None:
        continue
    card, info = T.rectify_card(bgr)
    strip = T.title_strip(card)
    methods[(setname, info["method"])] += 1
    rows.append({
        "set": setname, "file": fname, "truth": gt,
        "method": info["method"],
        "crop_w": bgr.shape[1], "crop_h": bgr.shape[0],
        # Effective title resolution = strip size scaled back to the ORIGINAL
        # crop's pixel density, since rectification upsamples to 813x1185.
        "eff_title_w": bgr.shape[1] * (T.TITLE_RIGHT - T.TITLE_LEFT),
        "eff_title_h": bgr.shape[0] * (T.TITLE_BOT - T.TITLE_TOP),
        "strip_sharp": T.strip_sharpness(strip),
        "crop_sharp": float(cv2.Laplacian(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY),
                                          cv2.CV_64F).var()),
    })

json.dump(rows, open(os.path.join(OUT, "test1_rectify.json"), "w"), indent=2)

print("=== rectification method used ===")
print(f"{'set':<12} {'method':<14} {'n':>4}")
print("-" * 34)
for (s, m), n in sorted(methods.items()):
    print(f"{s:<12} {m:<14} {n:>4}")

print("\n=== title strip resolution and sharpness (median) ===")
print(f"{'set':<12} {'n':>4} {'crop WxH':>13} {'eff title WxH':>15} "
      f"{'strip lap':>10} {'crop lap':>9}")
print("-" * 70)
for s in sorted({r["set"] for r in rows}):
    sub = [r for r in rows if r["set"] == s]
    md = lambda k: np.median([x[k] for x in sub])
    print(f"{s:<12} {len(sub):>4} "
          f"{md('crop_w'):>6.0f}x{md('crop_h'):<6.0f} "
          f"{md('eff_title_w'):>7.0f}x{md('eff_title_h'):<7.0f} "
          f"{md('strip_sharp'):>10.0f} {md('crop_sharp'):>9.0f}")

# Reference: what the database side gives us
dbf = T.db_folders()
ref = []
for b in ["stardust-dragon", "arcana-knight-joker", "kuriboh"]:
    if b in dbf:
        im = cv2.imread(dbf[b][0])
        card, _ = T.rectify_card(im)
        st = T.title_strip(card)
        ref.append((b, im.shape[1], im.shape[0],
                    im.shape[1] * (T.TITLE_RIGHT - T.TITLE_LEFT),
                    im.shape[0] * (T.TITLE_BOT - T.TITLE_TOP),
                    T.strip_sharpness(st)))
print("\n=== database reference ===")
print(f"{'card':<24} {'scan WxH':>12} {'title WxH':>12} {'strip lap':>10}")
print("-" * 62)
for b, w, h, tw, th, sp in ref:
    print(f"{b:<24} {w:>5}x{h:<6} {tw:>5.0f}x{th:<6.0f} {sp:>10.0f}")

# ---------------------------------------------------------------------------
# Visual check: strips are only useful if a human can read them
# ---------------------------------------------------------------------------
def montage(sel, path, label):
    if not sel:
        return
    SW, SH = 620, 90
    canvas = np.full((len(sel) * (SH + 22) + 8, SW + 8, 3), 255, np.uint8)
    for i, r in enumerate(sel):
        src = next(c for c in crops if c[1] == r["file"] and c[0] == r["set"])
        card, _ = T.rectify_card(cv2.imread(src[2]))
        st = cv2.resize(T.title_strip(card), (SW, SH))
        y = i * (SH + 22) + 20
        canvas[y:y + SH, 4:4 + SW] = st
        cv2.putText(canvas, f"{r['truth']}  [{r['method']}] lap={r['strip_sharp']:.0f}",
                    (6, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    cv2.imwrite(path, canvas)
    print(f"  {label} -> {path}")


print("\n=== montages for visual legibility check ===")
for s in sorted({r["set"] for r in rows}):
    sub = [r for r in rows if r["set"] == s]
    sub = sorted(sub, key=lambda r: -r["strip_sharp"])
    pick = sub[:4] + sub[len(sub) // 2:len(sub) // 2 + 2] + sub[-3:]
    montage(pick, os.path.join(OUT, f"titles_{s}.png"), s)

dbsel = []
for b in ["stardust-dragon", "arcana-knight-joker", "kuriboh", "magikuriboh",
          "detonating-kuriboh", "monster-reborn", "monster-reborn-reborn"]:
    if b in dbf:
        dbsel.append({"file": None, "set": "db", "truth": b,
                      "method": "db", "strip_sharp": 0.0})
if dbsel:
    SW, SH = 620, 90
    canvas = np.full((len(dbsel) * (SH + 22) + 8, SW + 8, 3), 255, np.uint8)
    for i, r in enumerate(dbsel):
        card, _ = T.rectify_card(cv2.imread(dbf[r["truth"]][0]))
        st = cv2.resize(T.title_strip(card), (SW, SH))
        y = i * (SH + 22) + 20
        canvas[y:y + SH, 4:4 + SW] = st
        cv2.putText(canvas, r["truth"], (6, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    p = os.path.join(OUT, "titles_db.png")
    cv2.imwrite(p, canvas)
    print(f"  db reference -> {p}")

print("\nVERDICT: judge the montages by eye. If eval_video strips are unreadable")
print("the hybrid cannot rescue the blurry clip no matter how good the reranker,")
print("because the discriminating information is not present in the pixels.")
print(f"\nwrote {os.path.join(OUT, 'test1_rectify.json')}")
