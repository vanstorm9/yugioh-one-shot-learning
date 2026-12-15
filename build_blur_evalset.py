#!/usr/bin/env python3
"""
Build a blur-inclusive eval set from test-vid/1.mp4.

Unlike build_video_evalset.py, which rejects crops below Laplacian variance 60
as "too blurry to label", this keeps the light/motion-blur regime that real
handheld video actually produces (the crops the deployed gate abstains on).
Labelling is safe here because the clip pans across three known cards in fixed
frame windows, so every in-window crop of the largest (in-focus) box is that
card. Transition frames (hand occluding / no card) fall between windows and are
dropped.
"""
import os, json
import cv2, numpy as np
from ultralytics import YOLO

VIDEO = "test-vid/1.mp4"
OUT   = "eval_video_blur"
YOLO_W = "./savedModels/detector_yolov8n_v2.pt"
STRIDE, MIN_CONF, MIN_BLUR, MIN_SIZE = 5, 0.80, 2.0, 150

# frame window -> ground-truth card (verified visually)
WINDOWS = [(0, 80, "Arcana-Knight-Joker"),
           (105, 305, "YDragon-Head"),
           (380, 445, "The-Flute-of-Summoning-Dragon")]

def label_for(f):
    for lo, hi, name in WINDOWS:
        if lo <= f <= hi:
            return name
    return None

os.makedirs(os.path.join(OUT, "crops"), exist_ok=True)
yolo = YOLO(YOLO_W)
cap = cv2.VideoCapture(VIDEO)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
manifest = []
for f in range(0, total, STRIDE):
    label = label_for(f)
    if label is None:
        continue
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ret, frame = cap.read()
    if not ret:
        continue
    res = yolo(frame, conf=MIN_CONF, verbose=False)
    b = res[0].boxes
    if b is None or len(b) == 0:
        continue
    xyxy = b.xyxy.cpu().numpy(); confs = b.conf.cpu().numpy()
    classes = b.cls.cpu().numpy().astype(int)
    # largest box = the in-focus card as the camera moves in. Class 0 only: a nearer
    # card_back would otherwise win on area and be saved under the face-up card's label.
    areas = [(x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in xyxy]
    fronts = [i for i in range(len(xyxy)) if classes[i] == 0]
    if not fronts:
        continue
    k = max(fronts, key=lambda i: areas[i])
    x1, y1, x2, y2 = map(int, xyxy[k])
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
    if (x2 - x1) < MIN_SIZE or (y2 - y1) < MIN_SIZE:
        continue
    crop = frame[y1:y2, x1:x2]
    blur = cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    if blur < MIN_BLUR:
        continue
    name = f"f{f:05d}.png"
    cv2.imwrite(os.path.join(OUT, "crops", name), crop)
    manifest.append({"file": name, "frame": f, "box": [x1, y1, x2, y2],
                     "yolo_conf": float(confs[k]), "blur": float(blur),
                     "label": label})
cap.release()
json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w"), indent=2)

from collections import Counter
lc = Counter(m["label"] for m in manifest)
bl = np.array([m["blur"] for m in manifest])
print(f"kept {len(manifest)} crops -> {OUT}/")
print("labels:", dict(lc))
print(f"blur: min {bl.min():.0f}  med {np.median(bl):.0f}  max {bl.max():.0f}"
      f"  (<60: {(bl<60).mean()*100:.0f}%)")
