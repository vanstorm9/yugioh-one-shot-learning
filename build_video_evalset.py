#!/usr/bin/env python3
"""
Extract a labelled evaluation set from test videos.

Runs YOLO over the video, keeps high-confidence card-front detections, and
saves each crop as a PNG plus a manifest JSON.  Card names are filled in by
hand (or by a vision pass) into ground_truth.json afterwards.

Usage:
  python build_video_evalset.py --video test-vid/0.mp4 --out eval_video
  python build_video_evalset.py --video test-vid/0.mp4 --min-conf 0.80 --stride 15
"""

import os
import json
import argparse
import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--video",    default="test-vid/0.mp4")
ap.add_argument("--out",      default="eval_video")
ap.add_argument("--yolo",     default="/opt/homebrew/runs/detect/card_yolov8n_v2/weights/best.pt")
ap.add_argument("--min-conf", type=float, default=0.80,
                help="Only keep detections at least this confident (clear cards only)")
ap.add_argument("--stride",   type=int, default=10,
                help="Sample every Nth frame")
ap.add_argument("--min-blur", type=float, default=60.0,
                help="Reject crops with Laplacian variance below this (too blurry to label)")
ap.add_argument("--min-size", type=int, default=120,
                help="Reject crops smaller than this on either side")
args = ap.parse_args()

os.makedirs(args.out, exist_ok=True)
crops_dir = os.path.join(args.out, "crops")
os.makedirs(crops_dir, exist_ok=True)

from ultralytics import YOLO
yolo = YOLO(args.yolo)

cap = cv2.VideoCapture(args.video)
if not cap.isOpened():
    raise RuntimeError(f"Cannot open {args.video}")

total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"{args.video}: {total} frames, sampling every {args.stride}")

manifest = []
kept = 0

for frame_idx in range(0, total, args.stride):
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    if not ret:
        continue

    results = yolo(frame, conf=args.min_conf, verbose=False)
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        continue

    xyxy    = boxes.xyxy.cpu().numpy()
    confs   = boxes.conf.cpu().numpy()
    classes = boxes.cls.cpu().numpy().astype(int)

    for det_i, (box, conf, cls) in enumerate(zip(xyxy, confs, classes)):
        if cls != 0:          # card fronts only
            continue
        x1, y1, x2, y2 = map(int, box)
        x1, y1 = max(0, x1), max(0, y1)
        x2 = min(frame.shape[1], x2)
        y2 = min(frame.shape[0], y2)

        if (x2 - x1) < args.min_size or (y2 - y1) < args.min_size:
            continue

        crop = frame[y1:y2, x1:x2]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        blur = cv2.Laplacian(gray, cv2.CV_64F).var()
        if blur < args.min_blur:
            continue

        name = f"f{frame_idx:05d}_d{det_i}.png"
        cv2.imwrite(os.path.join(crops_dir, name), crop)
        manifest.append({
            "file":      name,
            "frame":     frame_idx,
            "box":       [x1, y1, x2, y2],
            "yolo_conf": float(conf),
            "blur":      float(blur),
            "label":     None,      # ← fill in by hand / vision pass
        })
        kept += 1

cap.release()

manifest_path = os.path.join(args.out, "manifest.json")
with open(manifest_path, "w") as f:
    json.dump(manifest, f, indent=2)

print(f"Kept {kept} crops → {crops_dir}")
print(f"Manifest → {manifest_path}")
print("Next: fill in the 'label' field for each entry, then run eval_video_set.py")
