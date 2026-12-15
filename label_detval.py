#!/usr/bin/env python3
"""
Build a real-image detector validation set with oriented-box labels.

Proposals come from FastSAM (everything mode, filtered to card-shaped masks)
plus the current detector; a person then reviews numbered overlays and writes
edits. Labels follow generate_detection_dataset.py: class 0 = card front,
1 = card back, one box per pile (its top card), YOLO-OBB corners.

  python label_detval.py gather            # copy frames into detection_val/images
  python label_detval.py propose           # proposals + numbered review sheets
  python label_detval.py apply             # edits.json -> labels/ + final sheets

stream_detector_data.py reuses propose/apply on its val/test splits by
pointing OUT (and OLD_YOLO, the proposal detector) elsewhere.

edits.json, per image stem (all keys optional):
  {"keep": [ids] | "all", "drop": [ids], "back": [ids],
   "add": [[x, y, cls], ...],   # point prompt for a missed card, image pixels
   "box": [[x1, y1, x2, y2, cls], ...]}   # explicit box, where a point prompt
                                          # segments the artwork, not the card
"""
import os
import sys
import glob
import json
import argparse

import cv2
import numpy as np

OUT       = "./detection_val"
FASTSAM   = os.path.expanduser("~/data/models/FastSAM-s.pt")
OLD_YOLO  = "./savedModels/detector_yolov8n_v2.pt"
VERIFY    = os.path.expanduser("~/data/yt_tournament/discovery/verify")
WCS_FIELD = "/tmp/ytpilot/field"
WCS_TIMES = [300, 700, 1100, 1500, 1900, 2300, 2700, 3100]
WEBCAM    = [("test0.mp4", (0.3, 0.7)), ("test1.mp4", (0.3, 0.7)),
             ("test-vid/1.mp4", (0.3, 0.7))]
# Indices into the per-video verify picks (one middle frame per video) that
# show physical cards: tables, handheld and overhead streams. Simulators,
# anime and interviews are excluded.
VERIFY_PICKS = [1, 3, 5, 6, 7, 10, 12, 13, 19, 20, 21, 25, 27, 28, 35, 38,
                42, 48, 51, 54, 55, 58]

ASPECT  = (1.2, 1.75)    # card long/short side, allowing perspective and sleeves
FILL    = 0.78           # mask area / its min-area rect
AREA    = (0.0004, 0.35) # rect area as a fraction of the image


def verify_picks():
    by = {}
    for f in sorted(glob.glob(os.path.join(VERIFY, "*.jpg"))):
        by.setdefault(os.path.basename(f).rsplit("_", 1)[0], []).append(f)
    return [sorted(v)[len(v) // 2] for v in by.values()]


def gather():
    os.makedirs(os.path.join(OUT, "images"), exist_ok=True)
    picks = verify_picks()
    for i in VERIFY_PICKS:
        img = cv2.imread(picks[i])
        cv2.imwrite(os.path.join(OUT, "images", f"yt_{os.path.basename(picks[i])}"), img)
    layout = np.load("/tmp/ytpilot/overlay_layout.npy")
    for t in WCS_TIMES:
        t = t if layout[t] else int(np.flatnonzero(layout)[np.abs(np.flatnonzero(layout) - t).argmin()])
        img = cv2.imread(os.path.join(WCS_FIELD, f"{t + 1:05d}.jpg"))
        cv2.imwrite(os.path.join(OUT, "images", f"wcs_{t:05d}.jpg"), img)
    for path, fracs in WEBCAM:
        cap = cv2.VideoCapture(path)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for f in fracs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * f))
            ok, img = cap.read()
            if ok:
                stem = path.replace("/", "_").rsplit(".", 1)[0]
                cv2.imwrite(os.path.join(OUT, "images", f"cam_{stem}_{int(n * f):05d}.jpg"), img)
    print(f"{len(os.listdir(os.path.join(OUT, 'images')))} images in {OUT}/images")


def mask_to_obb(mask):
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, 0.0
    c = max(cnts, key=cv2.contourArea)
    rect = cv2.minAreaRect(c)
    (w, h) = rect[1]
    if min(w, h) < 4:
        return None, 0.0
    return cv2.boxPoints(rect), cv2.contourArea(c) / (w * h)


def card_like(box, fill, img_area):
    w = np.linalg.norm(box[0] - box[1])
    h = np.linalg.norm(box[1] - box[2])
    aspect = max(w, h) / max(1e-6, min(w, h))
    return (ASPECT[0] <= aspect <= ASPECT[1] and fill >= FILL
            and AREA[0] <= w * h / img_area <= AREA[1])


def obb_iou(a, b):
    inter, _ = cv2.intersectConvexConvex(np.float32(a), np.float32(b))
    union = cv2.contourArea(np.float32(a)) + cv2.contourArea(np.float32(b)) - inter
    return inter / union if union > 0 else 0.0


def dedupe(boxes):
    """Drop near-duplicates, keeping the larger box (masks often split a card)."""
    boxes = sorted(boxes, key=lambda b: -cv2.contourArea(np.float32(b[0])))
    kept = []
    for b in boxes:
        if all(obb_iou(b[0], k[0]) < 0.5 for k in kept):
            kept.append(b)
    return kept


def draw(img, boxes, numbered=True):
    vis = img.copy()
    for i, (box, cls, src) in enumerate(boxes):
        colour = (0, 255, 0) if cls == 0 else (0, 0, 255)
        cv2.polylines(vis, [np.int32(box)], True, colour, 2)
        if numbered:
            x, y = np.int32(box.mean(axis=0))
            cv2.putText(vis, str(i), (x - 8, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(vis, str(i), (x - 8, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return vis


def with_grid(img, step=50):
    vis = img.copy()
    h, w = vis.shape[:2]
    for x in range(0, w, step):
        cv2.line(vis, (x, 0), (x, h), (255, 255, 255), 1)
        cv2.putText(vis, str(x), (x + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
    for y in range(0, h, step):
        cv2.line(vis, (0, y), (w, y), (255, 255, 255), 1)
        cv2.putText(vis, str(y), (2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
    return vis


def propose():
    from ultralytics import FastSAM, YOLO
    sam, old = FastSAM(FASTSAM), YOLO(OLD_YOLO)
    os.makedirs(os.path.join(OUT, "review"), exist_ok=True)
    proposals = {}
    for path in sorted(glob.glob(os.path.join(OUT, "images", "*.jpg"))):
        stem = os.path.basename(path)[:-4]
        img = cv2.imread(path)
        area = img.shape[0] * img.shape[1]
        boxes = []
        r = sam(path, device="mps", retina_masks=True, imgsz=1024, conf=0.25, iou=0.7, verbose=False)[0]
        if r.masks is not None:
            for m in r.masks.data.cpu().numpy():
                box, fill = mask_to_obb(m)
                if box is not None and card_like(box, fill, area):
                    boxes.append((box, 0, "sam"))
        det = old(path, conf=0.25, imgsz=1024, verbose=False)[0]
        if det.obb is not None:
            for q, c in zip(det.obb.xyxyxyxy.cpu().numpy(), det.obb.cls.cpu().numpy()):
                boxes.append((np.float32(q), int(c), "yolo"))
        else:
            for (x1, y1, x2, y2), c in zip(det.boxes.xyxy.cpu().numpy(), det.boxes.cls.cpu().numpy()):
                boxes.append((np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]), int(c), "yolo"))
        boxes = dedupe(boxes)
        proposals[stem] = [{"box": b.tolist(), "cls": c, "src": s} for b, c, s in boxes]
        cv2.imwrite(os.path.join(OUT, "review", f"{stem}.jpg"), with_grid(draw(img, boxes)))
    json.dump(proposals, open(os.path.join(OUT, "proposals.json"), "w"))
    print(f"proposals for {len(proposals)} images -> {OUT}/review")


def point_box(sam, path, x, y):
    r = sam(path, device="mps", retina_masks=True, imgsz=1024, points=[[x, y]], labels=[1],
            verbose=False)[0]
    if r.masks is None:
        return None
    box, _ = mask_to_obb(r.masks.data.cpu().numpy()[0])
    return box


def apply():
    from ultralytics import FastSAM
    sam = FastSAM(FASTSAM)
    proposals = json.load(open(os.path.join(OUT, "proposals.json")))
    edits = json.load(open(os.path.join(OUT, "edits.json")))
    os.makedirs(os.path.join(OUT, "labels"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "final"), exist_ok=True)
    total = 0
    for stem, e in edits.items():
        path = os.path.join(OUT, "images", f"{stem}.jpg")
        img = cv2.imread(path)
        h, w = img.shape[:2]
        props = proposals[stem]
        keep = range(len(props)) if e.get("keep", "all") == "all" else e["keep"]
        drop, back = set(e.get("drop", [])), set(e.get("back", []))
        boxes = [(np.float32(props[i]["box"]), 1 if i in back else 0, "kept")
                 for i in keep if i not in drop]
        for x1, y1, x2, y2, cls in e.get("box", []):
            boxes.append((np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]), cls, "boxed"))
        for x, y, cls in e.get("add", []):
            box = point_box(sam, path, x, y)
            if box is None:
                print(f"  {stem}: no mask at ({x}, {y})")
                continue
            boxes.append((box, cls, "added"))
        # Point prompts on one fanned pile can return the same mask twice.
        boxes = [b for i, b in enumerate(boxes)
                 if all(obb_iou(b[0], o[0]) < 0.7 for o in boxes[:i])]
        with open(os.path.join(OUT, "labels", f"{stem}.txt"), "w") as f:
            for box, cls, _ in boxes:
                # Keep the label a rectangle: clipping corners per-coordinate drags one
                # corner sideways and skews the quad, so the AP50 this eval set reports
                # is measured against ground truth that is not the card's real box.
                pts = box / np.float32([w, h])
                if (pts < 0).any() or (pts > 1).any():
                    c = np.clip(pts, 0, 1)
                    (x1, y1), (x2, y2) = c.min(axis=0), c.max(axis=0)
                    pts = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
                f.write(f"{cls} " + " ".join(f"{v:.6f}" for v in pts.ravel()) + "\n")
        cv2.imwrite(os.path.join(OUT, "final", f"{stem}.jpg"), draw(img, boxes))
        total += len(boxes)
    print(f"{total} boxes over {len(edits)} images -> {OUT}/labels")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gather", "propose", "apply"])
    args = ap.parse_args()
    {"gather": gather, "propose": propose, "apply": apply}[args.cmd]()
