#!/usr/bin/env python3
"""
Can title-strip sharpness predict a failed OCR decode, before paying for it?

OCR costs roughly 1s per detection (three contrast variants x two segmentation
modes), and on blurry footage nearly every detection triggers it — 2279 ms/frame,
too slow for a live webcam.  Most of those calls are wasted: the strip is a grey
smear and no decode is possible.

`strip_sharpness` is a single Laplacian variance, essentially free.  If it
separates "decode will be usable" from "decode will be junk", it can gate the
expensive stage.

Success criterion: a threshold that skips a large share of calls while losing
none of the decodes that actually identify a card.  Losing even a few would
trade accuracy for speed, which is not the deal we want.

Usage:
  python test_strip_sharpness_guard.py
  python test_strip_sharpness_guard.py --video-frames 60
"""

import os
import sys
import json
import time
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
os.chdir(REPO)

ap = argparse.ArgumentParser()
ap.add_argument("--video", default="test-vid/0.mp4")
ap.add_argument("--video-frames", type=int, default=60,
                help="Sampled frames of real footage, where the wasted calls live")
ap.add_argument("--yolo", default="/opt/homebrew/runs/detect/card_yolov8n_v2/weights/best.pt")
args = ap.parse_args()

OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

import cv2
import title_ocr

folders = [f for f in os.listdir("cardDatabaseFull")
           if os.path.isdir(os.path.join("cardDatabaseFull", f))]
ALL_NAMES = sorted({title_ocr.card_name_key(f) for f in folders})
print(f"{len(ALL_NAMES)} card names\n")


def probe(crop, truth_key=None):
    """Rectify, measure the strip, then decode — recording both and the cost."""
    card, method = title_ocr.rectify_card(crop)
    strip = title_ocr.title_strip(card)
    sharp = title_ocr.strip_sharpness(strip)
    t0 = time.perf_counter()
    decodes = title_ocr.read_title_candidates(strip)
    ocr_ms = 1000 * (time.perf_counter() - t0)

    # "usable" = some decode identifies a card from the whole database
    best = (None, 0.0, 0.0, False)
    for d in decodes:
        nm, r, mg, tr = title_ocr.match_database(d, ALL_NAMES)
        if r > best[1]:
            best = (nm, r, mg, tr)
    return {"sharp": sharp, "rect": method, "ocr_ms": ocr_ms,
            "n_decodes": len(decodes),
            "db_name": best[0], "db_ratio": best[1], "db_margin": best[2],
            "db_trusted": bool(best[3]),
            "correct": bool(best[3] and truth_key and best[0] == truth_key)}


rows = []

# Labelled crops: these carry the ground truth, so "usable AND correct" is knowable
for s in ("eval_video", "eval_real"):
    for m in json.load(open(f"{s}/manifest.json")):
        crop = cv2.imread(f"{s}/crops/{m['file']}")
        if crop is None:
            continue
        gt = title_ocr.card_name_key(m["label"] + "-0-0")
        r = probe(crop, gt)
        r.update(src=s, file=m["file"])
        rows.append(r)
    print(f"  {s}: done", flush=True)

# Real video detections: unlabelled, but this is where the wasted calls occur
from ultralytics import YOLO
yolo = YOLO(args.yolo)
cap = cv2.VideoCapture(args.video)
tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
stride = max(1, tot // args.video_frames)
for f in range(0, tot, stride):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, fr = cap.read()
    if not ok:
        continue
    b = yolo(fr, conf=0.5, verbose=False)[0].boxes
    if b is None or not len(b):
        continue
    for box, k in zip(b.xyxy.cpu().numpy(), b.cls.cpu().numpy().astype(int)):
        if k != 0:
            continue
        x1, y1, x2, y2 = (int(v) for v in box)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(fr.shape[1], x2), min(fr.shape[0], y2)
        if x2 - x1 < 60 or y2 - y1 < 60:
            continue
        r = probe(fr[y1:y2, x1:x2])
        r.update(src="video", file=f"f{f}")
        rows.append(r)
cap.release()
print(f"  video: done ({sum(1 for r in rows if r['src']=='video')} detections)\n")

json.dump(rows, open(os.path.join(OUT, "strip_sharpness.json"), "w"), indent=2)

usable = [r for r in rows if r["db_trusted"]]
junk = [r for r in rows if not r["db_trusted"]]
print(f"{len(rows)} detections: {len(usable)} produced a trusted identification, "
      f"{len(junk)} did not")
print(f"mean OCR cost {np.mean([r['ocr_ms'] for r in rows]):.0f} ms\n")

print("=== strip sharpness by outcome ===")
for tag, sel in (("trusted decode", usable), ("no usable decode", junk)):
    if not sel:
        continue
    v = [r["sharp"] for r in sel]
    print(f"  {tag:<20} n={len(sel):<4} min {min(v):>8.1f}  p10 {np.percentile(v,10):>8.1f}  "
          f"median {np.median(v):>8.1f}  max {max(v):>9.1f}")

print("\n=== threshold sweep: skip OCR when strip sharpness < t ===")
print(f"{'t':>8} {'calls skipped':>14} {'trusted kept':>13} {'trusted lost':>13} {'ms saved/det':>13}")
print("-" * 66)
total_ms = sum(r["ocr_ms"] for r in rows)
best = None
for t in [0, 1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 200]:
    skipped = [r for r in rows if r["sharp"] < t]
    lost = [r for r in skipped if r["db_trusted"]]
    kept = len(usable) - len(lost)
    saved = sum(r["ocr_ms"] for r in skipped) / len(rows)
    print(f"{t:>8} {len(skipped):>6}/{len(rows):<7} {kept:>13} {len(lost):>13} {saved:>12.0f}")
    if not lost and (best is None or len(skipped) > best[1]):
        best = (t, len(skipped), saved)

if best:
    t, nskip, saved = best
    print(f"\nlargest threshold losing NO trusted decode: sharpness >= {t}")
    print(f"  skips {nskip}/{len(rows)} calls ({100*nskip/len(rows):.0f}%), "
          f"saves ~{saved:.0f} ms per detection on average")
    json.dump({"min_strip_sharpness": t, "skipped_frac": nskip / len(rows)},
              open(os.path.join(OUT, "chosen_threshold.json"), "w"), indent=2)
else:
    print("\nNo threshold skips anything without losing a trusted decode.")

print("\n=== per-source view (video is where the waste is) ===")
print(f"{'source':<12} {'n':>4} {'trusted':>8} {'median sharp':>13} {'mean ocr ms':>12}")
for s in sorted({r["src"] for r in rows}):
    sel = [r for r in rows if r["src"] == s]
    print(f"{s:<12} {len(sel):>4} {sum(r['db_trusted'] for r in sel):>8} "
          f"{np.median([r['sharp'] for r in sel]):>13.1f} "
          f"{np.mean([r['ocr_ms'] for r in sel]):>12.0f}")
