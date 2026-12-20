#!/usr/bin/env python3
"""
Score card detectors on the real-image set built by label_detval.py.

Class-agnostic (front and back both count as "card"): AP50, plus recall and
precision at --conf. IoU is computed on axis-aligned boxes so an AABB detector
and an OBB detector are compared on equal terms; OBB models also report AP50
on rotated-box IoU. Results are split by source: wcs (the WCS 2025 final, whose
mat is in the synthetic training data), yt (other YouTube events), cam (own
webcam).

  python eval_detector.py --model savedModels/detector_yolov8n_v2.pt
  python eval_detector.py --model savedModels/detector_obb_v3_ep1.pt --imgsz 1024
"""
import os
import glob
import json
import argparse
from collections import defaultdict

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--data",  nargs="+", default=["./detection_val"],
                help="Roots with images/ + labels/; images without a label file "
                     "(not yet reviewed) are skipped.")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--conf",  type=float, default=0.25, help="Operating point for P/R.")
ap.add_argument("--tag",   default="")
ap.add_argument("--out",   default=None, help="Append a JSON result line here.")
args = ap.parse_args()


def aabb(q):
    return np.concatenate([q.min(axis=0), q.max(axis=0)])


def iou_aabb(a, b):
    a, b = aabb(a), aabb(b)
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def iou_obb(a, b):
    a, b = cv2.convexHull(np.float32(a)), cv2.convexHull(np.float32(b))
    inter, _ = cv2.intersectConvexConvex(a, b)
    union = cv2.contourArea(a) + cv2.contourArea(b) - inter
    return inter / union if union > 0 else 0.0


def load_gt(label_path, w, h):
    path = label_path
    rows = [l.split() for l in open(path) if l.strip()]
    return [np.float32(r[1:]).reshape(4, 2) * np.float32([w, h]) for r in rows]


def predict(model, path):
    r = model(path, imgsz=args.imgsz, conf=0.001, verbose=False)[0]
    if getattr(r, "obb", None) is not None:
        quads = r.obb.xyxyxyxy.cpu().numpy()
        conf = r.obb.conf.cpu().numpy()
    else:
        xyxy = r.boxes.xyxy.cpu().numpy()
        quads = np.stack([xyxy[:, [0, 1]], xyxy[:, [2, 1]], xyxy[:, [2, 3]], xyxy[:, [0, 3]]], axis=1) \
            if len(xyxy) else np.zeros((0, 4, 2), np.float32)
        conf = r.boxes.conf.cpu().numpy()
    return list(zip(quads, conf))


def evaluate(items, iou_fn):
    """items: [(gts, preds)] per image. Returns AP50, recall and precision at --conf."""
    scored, n_gt = [], 0
    tp_at = fp_at = 0
    for gts, preds in items:
        n_gt += len(gts)
        used = set()
        for q, c in sorted(preds, key=lambda p: -p[1]):
            best, bi = 0.0, -1
            for i, g in enumerate(gts):
                if i not in used:
                    v = iou_fn(q, g)
                    if v > best:
                        best, bi = v, i
            hit = best >= 0.5
            if hit:
                used.add(bi)
            scored.append((c, hit))
            if c >= args.conf:
                tp_at += hit
                fp_at += not hit
    scored.sort(key=lambda s: -s[0])
    hits = np.array([s[1] for s in scored], dtype=np.float32)
    tp, fp = np.cumsum(hits), np.cumsum(1 - hits)
    rec = tp / max(n_gt, 1)
    prec = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[1], prec, [0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    ap50 = float(np.sum((mrec[1:] - mrec[:-1]) * mpre[1:]))
    return {"ap50": 100 * ap50, "recall": 100 * tp_at / max(n_gt, 1),
            "precision": 100 * tp_at / max(tp_at + fp_at, 1), "n_gt": n_gt,
            "n_img": len(items), "fp": fp_at,
            "fp_per_img": fp_at / max(len(items), 1)}


from ultralytics import YOLO
model = YOLO(args.model)
groups = defaultdict(list)
is_obb = False
for root in args.data:
    for path in sorted(glob.glob(os.path.join(root, "images", "*.jpg"))):
        stem = os.path.basename(path)[:-4]
        label_path = os.path.join(root, "labels", f"{stem}.txt")
        if not os.path.exists(label_path):
            continue
        h, w = cv2.imread(path).shape[:2]
        preds = predict(model, path)
        is_obb = is_obb or model.task == "obb"
        gt = load_gt(label_path, w, h)
        item = (gt, preds)
        # Card-free frames score their own row: AP50/R/P are undefined with no GT,
        # and mixing them into wcs/yt/cam would break comparison with earlier rounds.
        if not gt:
            groups["bg"].append(item)
            continue
        src = "cam" if stem.startswith("cam_") else "wcs" if stem.startswith(("wcs_", "ax8AUgBOhQw")) else "yt"
        groups[src].append(item)
        groups["all"].append(item)

result = {"tag": args.tag, "model": args.model, "imgsz": args.imgsz, "rows": {}}
print(f"\n{args.tag or args.model}  (imgsz {args.imgsz}, P/R at conf {args.conf})")
for g in ["wcs", "yt", "cam", "all"]:
    r = evaluate(groups[g], iou_aabb)
    line = f"  {g:<4} n={r['n_gt']:>3}  AP50 {r['ap50']:5.1f}  R {r['recall']:5.1f}  P {r['precision']:5.1f}"
    if is_obb:
        r["ap50_obb"] = evaluate(groups[g], iou_obb)["ap50"]
        line += f"   AP50(obb) {r['ap50_obb']:5.1f}"
    result["rows"][g] = r
    print(line)
if groups["bg"]:
    r = evaluate(groups["bg"], iou_aabb)
    result["rows"]["bg"] = r
    print(f"  bg   {r['n_img']:>3} card-free frames  "
          f"FP {r['fp']:>5}  FP/frame {r['fp_per_img']:6.2f}   (lower is better)")
if args.out:
    with open(args.out, "a") as f:
        f.write(json.dumps(result) + "\n")
