#!/usr/bin/env python3
"""
TEST 3 — End-to-end: does the gate suppress the wrong labels on real footage?

Tests 1 and 2 say the retrieval margin (top1 - top2) predicts correctness.  This
test applies candidate gates to every detection in test-vid/0.mp4 and reports
what a user would actually see: how many labels are displayed, how many are
right, and how often we abstain.

Correctness proxy: test-vid/0.mp4 contains exactly four cards (verified by eye
when the eval set was labelled), so a displayed label counts as correct if it is
one of those four.  That is an UPPER BOUND on precision — it would credit a
Stardust box labelled "Flute" — so the true numbers are no better than these.

Usage:
  python test3_end_to_end_video.py
  python test3_end_to_end_video.py --stride 5
"""

import os
import sys
import json
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--video",     default=os.path.join(C.REPO, "test-vid", "0.mp4"))
ap.add_argument("--yolo",      default=os.path.join(C.REPO, "savedModels", "detector_yolov8n_v2.pt"))
ap.add_argument("--stride",    type=int,   default=3)
ap.add_argument("--yolo-conf", type=float, default=0.50)
args = ap.parse_args()

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

# The four cards actually present in this clip
PRESENT = {"stardust-dragon", "arcana-knight-joker",
           "the-flute-of-summoning-dragon", "ydragon-head"}

import cv2

vec, names, bases = C.load_index()
extractor = C.get_extractor()

from ultralytics import YOLO
yolo = YOLO(args.yolo)

cap = cv2.VideoCapture(args.video)
if not cap.isOpened():
    raise SystemExit(f"cannot open {args.video}")
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

dets = []
frames_seen = 0
for f in range(0, total, args.stride):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, frame = cap.read()
    if not ok:
        continue
    frames_seen += 1
    boxes = yolo(frame, conf=args.yolo_conf, verbose=False)[0].boxes
    if boxes is None or len(boxes) == 0:
        continue
    xyxy = boxes.xyxy.cpu().numpy()
    cls = boxes.cls.cpu().numpy().astype(int)
    for box, k in zip(xyxy, cls):
        if k != 0:                     # card fronts only
            continue
        x1, y1, x2, y2 = (int(v) for v in box)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
        if x2 - x1 < 60 or y2 - y1 < 60:
            continue
        crop = frame[y1:y2, x1:x2]
        emb = extractor.extract_array(crop)
        sims = np.asarray(vec @ emb)
        rsig, top = C.retrieval_signals(sims, bases, k=5)
        sh = C.sharpness_signals(crop)
        dets.append({"frame": f, "pred": top[0][0],
                     "sim": rsig["sim"], "margin": rsig["margin"],
                     "lap": sh["lap"], "minside": sh["minside"],
                     "correct": top[0][0] in PRESENT})
cap.release()

json.dump(dets, open(os.path.join(OUT, "test3_video_detections.json"), "w"), indent=2)

n = len(dets)
base_correct = sum(d["correct"] for d in dets)
print(f"video: {args.video}")
print(f"sampled {frames_seen} frames (every {args.stride} of {total}), "
      f"yolo_conf={args.yolo_conf}")
print(f"{n} card-front detections, {base_correct} would-be-correct "
      f"({100*base_correct/max(1,n):.1f}%)\n")


def apply_gate(name, fn):
    shown = [d for d in dets if fn(d)]
    c = sum(d["correct"] for d in shown)
    prec = 100 * c / len(shown) if shown else float("nan")
    return {"gate": name, "shown": len(shown), "correct": c,
            "wrong": len(shown) - c,
            "precision": prec,
            "abstain_pct": 100 * (n - len(shown)) / n if n else 0.0}


GATES = [
    ("no gate",                       lambda d: True),
    ("sim >= 0.70  (current)",        lambda d: d["sim"] >= 0.70),
    ("sim >= 0.75",                   lambda d: d["sim"] >= 0.75),
    ("sim >= 0.80",                   lambda d: d["sim"] >= 0.80),
    ("lap >= 100",                    lambda d: d["lap"] >= 100),
    ("lap >= 300",                    lambda d: d["lap"] >= 300),
    ("margin >= 0.015",               lambda d: d["margin"] >= 0.015),
    ("margin >= 0.021",               lambda d: d["margin"] >= 0.021),
    ("margin >= 0.027",               lambda d: d["margin"] >= 0.027),
    ("margin >= 0.040",               lambda d: d["margin"] >= 0.040),
    ("sim>=0.70 AND margin>=0.021",   lambda d: d["sim"] >= 0.70 and d["margin"] >= 0.021),
    ("sim>=0.70 AND margin>=0.027",   lambda d: d["sim"] >= 0.70 and d["margin"] >= 0.027),
]

rows = [apply_gate(nm, fn) for nm, fn in GATES]

print(f"{'gate':<32} {'shown':>6} {'correct':>8} {'wrong':>6} "
      f"{'precision':>10} {'abstain':>8}")
print("-" * 76)
for r in rows:
    print(f"{r['gate']:<32} {r['shown']:>6} {r['correct']:>8} {r['wrong']:>6} "
          f"{r['precision']:>9.1f}% {r['abstain_pct']:>7.1f}%")

json.dump(rows, open(os.path.join(OUT, "test3_gates.json"), "w"), indent=2)

# Distribution comparison: are correct and wrong detections separable here?
print("\n=== signal distributions on this video ===")
print(f"{'signal':<10} {'correct mean':>13} {'wrong mean':>12} {'AUC':>7}")
print("-" * 46)
lab = [d["correct"] for d in dets]
for s in ["margin", "sim", "lap", "minside"]:
    v = [d[s] for d in dets]
    cm = np.mean([x for x, l in zip(v, lab) if l]) if any(lab) else float("nan")
    wm = np.mean([x for x, l in zip(v, lab) if not l])
    print(f"{s:<10} {cm:>13.4f} {wm:>12.4f} {C.auc(v, lab):>7.3f}")

best = max((r for r in rows if r["shown"] > 0),
           key=lambda r: (r["precision"], r["shown"]))
print(f"\nVERDICT: highest precision gate is '{best['gate']}' -> "
      f"{best['precision']:.1f}% on {best['shown']} labels "
      f"({best['abstain_pct']:.1f}% abstained).")
print("Compare against 'no gate' and the current sim>=0.70 row above; a gate is")
print("only a win if it removes far more wrong labels than correct ones.")
print(f"\nwrote {os.path.join(OUT, 'test3_gates.json')}")
