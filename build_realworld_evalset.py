#!/usr/bin/env python3
"""
Build an eval set (same manifest format as build_video_evalset.py) from the
labelled real-world photos in eval_real_world/images.

Labels come from the filename stem: pot_of_greed_065.png -> Pot-of-Greed.
Unlabelled scrapes (flickr_*, reddit_*) are skipped.  YOLO crops each card out
of the photo; if YOLO finds nothing the whole image is used as the crop, since
many of these photos are already tightly framed on a single card.

Usage:
  python build_realworld_evalset.py --out eval_real
"""

import os
import re
import json
import argparse
import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--src",      default="eval_real_world/images")
ap.add_argument("--out",      default="eval_real")
ap.add_argument("--card-db",  default="cardDatabaseFull")
ap.add_argument("--yolo",     default="/opt/homebrew/runs/detect/card_yolov8n_v2/weights/best.pt")
ap.add_argument("--min-conf", type=float, default=0.50)
ap.add_argument("--min-size", type=int,   default=100)
args = ap.parse_args()

SKIP_PREFIX = ("flickr", "reddit")


def stem_to_label(fn):
    """pot_of_greed_065.png -> Pot-of-Greed  (matches DB folder convention)"""
    stem = os.path.splitext(fn)[0]
    stem = re.sub(r"_\d+$", "", stem)              # drop trailing index
    words = stem.split("_")
    # DB keeps small joining words lowercase: Pot-of-Greed, The-Flute-of-Summoning-Dragon
    small = {"of", "the", "a", "an", "and", "to", "in", "on", "for"}
    parts = [w if (i > 0 and w in small) else w.capitalize()
             for i, w in enumerate(words)]
    return "-".join(parts)


# Resolve each label against the actual DB folders (case-insensitive)
db_folders = os.listdir(args.card_db)


def base_of(folder):
    p = folder.split("-")
    while p and p[-1].isdigit():
        p.pop()
    return "-".join(p).lower()


db_bases = {base_of(f) for f in db_folders}

os.makedirs(args.out, exist_ok=True)
crops_dir = os.path.join(args.out, "crops")
os.makedirs(crops_dir, exist_ok=True)

from ultralytics import YOLO
yolo = YOLO(args.yolo)

manifest = []
missing_labels = set()

for fn in sorted(os.listdir(args.src)):
    if fn.startswith(SKIP_PREFIX) or not fn.lower().endswith((".jpg", ".jpeg", ".png")):
        continue
    label = stem_to_label(fn)
    if label.lower() not in db_bases:
        missing_labels.add(label)
        continue

    img = cv2.imread(os.path.join(args.src, fn))
    if img is None:
        continue

    res = yolo(img, conf=args.min_conf, verbose=False)
    boxes = res[0].boxes
    crops = []
    if boxes is not None and len(boxes):
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        # Keep the single most confident card-front box: these photos are
        # framed on one card, extra boxes are usually duplicates or artefacts.
        cand = [(c, b) for b, c, k in zip(xyxy, confs, clss) if k == 0]
        if cand:
            conf, box = max(cand, key=lambda t: t[0])
            x1, y1, x2, y2 = map(int, box)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
            if (x2 - x1) >= args.min_size and (y2 - y1) >= args.min_size:
                crops.append((img[y1:y2, x1:x2], float(conf), [x1, y1, x2, y2]))

    # No whole-image fallback: eval_real_world was scraped by keyword, so many
    # images are not cards at all (cosplay photos, LEGO renders, a literal
    # lightning photo for "raigeki").  Requiring a YOLO card detection is what
    # keeps those out of the eval set.
    if not crops:
        continue

    for crop, conf, box in crops:
        name = os.path.splitext(fn)[0] + ".png"
        cv2.imwrite(os.path.join(crops_dir, name), crop)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        manifest.append({
            "file": name, "frame": -1, "box": box,
            "yolo_conf": conf,
            "blur": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
            "label": label,
        })

json.dump(manifest, open(os.path.join(args.out, "manifest.json"), "w"), indent=2)

from collections import Counter
print(f"{len(manifest)} crops -> {crops_dir}")
for card, n in Counter(m["label"] for m in manifest).most_common():
    print(f"  {card:<24} {n}")
if missing_labels:
    print(f"\nSkipped (label not in DB): {sorted(missing_labels)}")
print(f"\nManifest -> {os.path.join(args.out, 'manifest.json')}")
