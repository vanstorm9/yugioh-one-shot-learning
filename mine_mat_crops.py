#!/usr/bin/env python3
"""
Mine labelled face-up card crops from a webcam recording, and report where the true card ranks.

Face-up detections are tracked by IoU across frames. A track's identity is the card its
confident (gated-in) reads agree on (>= --min-reads, >= --agree of them); every frame of that
track, including the blurred, occluded or glary ones the gate rejected, gets that label.
Crops are rectified and turned upright by similarity to the identity's gallery scan.

Writes <out>/crops/*.jpg and <out>/pseudo.jsonl ({file, card, rank, shown, frame, track}), the
format finetune_arcface.py --extra-jsonl reads. rank is the identity's position among distinct
cards (0 = top-1, -1 = beyond --top-k).

  python mine_mat_crops.py --video recordings/live_20261208_000505_clean.mp4 --out ~/data/mat_crops/0505
"""
import argparse
import collections
import glob
import json
import os

import cv2
import numpy as np

from recognize import CardRecognizer, _card_key, _iou, _rectify

ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--top-k", type=int, default=50)
ap.add_argument("--min-reads", type=int, default=3)
ap.add_argument("--agree", type=float, default=0.8)
ap.add_argument("--min-center-std", type=float, default=4.0,
                help="Skip crops whose central area is this flat: washed out to white, nothing to learn")
ap.add_argument("--keep-shown-every", type=int, default=5,
                help="Save every Nth gated-in frame of a track (all gated-out frames are saved)")
a = ap.parse_args()

rec = CardRecognizer(yolo_path="savedModels/detector_obb_round4.pt",
                     index_path="savedModels/dino_index_b4.faiss",
                     meta_path="savedModels/dino_meta_b4.json",
                     lora_checkpoint="savedModels/dino_lora_broadcast_r3.pth",
                     whiten=True, use_title_ocr=False, top_k=a.top_k)

cap = cv2.VideoCapture(a.video)
tracks, live, f = [], [], 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    for d in rec.recognize(frame):
        if d.get("face_down") or d["quad"] is None:
            continue
        t = max(live, key=lambda t: _iou(t["box"], d["box"]), default=None)
        if t is None or _iou(t["box"], d["box"]) <= 0.3:
            t = {"id": len(tracks), "obs": []}
            tracks.append(t)
            live.append(t)
        t["box"], t["seen"] = d["box"], f
        t["obs"].append({"frame": f, "quad": d["quad"], "shown": d["show"],
                         "preds": [p["card_name"] for p in d["predictions"]],
                         "crop": _rectify(frame, d["quad"])})
    live = [t for t in live if f - t["seen"] <= 3]
    f += 1
    if f % 300 == 0:
        print(f"frame {f}: {len(tracks)} tracks", flush=True)

os.makedirs(os.path.join(a.out, "crops"), exist_ok=True)
rows, unlabelled = [], 0
for t in tracks:
    reads = [o["preds"][0] for o in t["obs"] if o["shown"] and o["preds"]]
    keys = collections.Counter(_card_key(r) for r in reads)
    if not keys or keys.most_common(1)[0][1] < max(a.min_reads, a.agree * len(reads)):
        unlabelled += len(t["obs"])
        continue
    key = keys.most_common(1)[0][0]
    card = collections.Counter(r for r in reads if _card_key(r) == key).most_common(1)[0][0]
    ref = rec.extractor.extract_array(cv2.imread(sorted(glob.glob(f"cardDatabaseFull/{card}/*.jpg"))[0]))
    n_shown = 0
    for o in t["obs"]:
        ranks = [_card_key(p) for p in o["preds"]]
        rank = ranks.index(key) if key in ranks else -1
        if o["shown"]:
            n_shown += 1
            if n_shown % a.keep_shown_every:
                rows.append({"card": card, "rank": rank, "shown": True, "frame": o["frame"],
                             "track": t["id"], "file": None})
                continue
        both = [o["crop"], cv2.rotate(o["crop"], cv2.ROTATE_180)]
        e = rec.extractor.extract_arrays(both)
        crop = both[int(np.argmax(e @ ref))]
        h, w = crop.shape[:2]
        if cv2.cvtColor(crop[h // 5:3 * h // 5, w // 5:4 * w // 5], cv2.COLOR_BGR2GRAY).std() < a.min_center_std:
            continue
        name = f"crops/t{t['id']:04d}_f{o['frame']:05d}.jpg"
        cv2.imwrite(os.path.join(a.out, name), crop)
        rows.append({"card": card, "rank": rank, "shown": o["shown"], "frame": o["frame"],
                     "track": t["id"], "file": name})

with open(os.path.join(a.out, "pseudo.jsonl"), "w") as fh:
    fh.writelines(json.dumps(r) + "\n" for r in rows if r["file"])

missed = [r["rank"] for r in rows if not r["shown"]]
print(f"{len(tracks)} tracks; labelled detections {len(rows)}, unlabelled {unlabelled}")
print(f"cards: {sorted(collections.Counter(r['card'] for r in rows).items())}")
if missed:
    b = collections.Counter("top-1" if r == 0 else "2-9" if 0 < r < 9 else f"10-{a.top_k}"
                            if r > 0 else f">{a.top_k}" for r in missed)
    print(f"gated-out detections of labelled tracks: {len(missed)}; true-card rank: {dict(b)}")
print(f"saved {sum(1 for r in rows if r['file'])} crops to {a.out}")
