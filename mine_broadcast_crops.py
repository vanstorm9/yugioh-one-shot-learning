#!/usr/bin/env python3
"""
Candidate real-broadcast crops for pseudo-labelling, from TRAINING-split tournament videos only.

For every spotlight event ("card X was just played") the OBB detector runs on frames over the next
few seconds and every card box is cut out upright. Which box is X is unknown here; a later pass keeps a
crop only when the recognizer's own top-1 over the full gallery equals X, which is a high-precision
filter because a random card matching the spotlight label by chance is ~1 in 14k.

Videos in eval/heldout_all.txt are skipped, so no held-out footage reaches training.

  python mine_broadcast_crops.py --out ~/data/yt_tournament/mined
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np
from ultralytics import YOLO

from recognize import _rectify

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=os.path.expanduser("~/data/yt_tournament"))
ap.add_argument("--out", default=os.path.expanduser("~/data/yt_tournament/mined"))
ap.add_argument("--detector", default="savedModels/detector_obb_round2.pt")
ap.add_argument("--conf", type=float, default=0.3)
ap.add_argument("--offsets", type=float, nargs="+", default=[2, 5, 8, 12, 16],
                help="seconds after the spotlight starts to sample")
ap.add_argument("--heldout", action="store_true",
                help="mine ONLY the held-out videos, for the event-level test (never for training)")
a = ap.parse_args()

held = set(open(os.path.join(a.root, "eval", "heldout_all.txt")).read().split())
det = YOLO(a.detector)
os.makedirs(a.out, exist_ok=True)
rows_path = os.path.join(a.out, "crops.jsonl")
done = {json.loads(line)["id"] for line in open(rows_path)} if os.path.exists(rows_path) else set()

for mp in sorted(glob.glob(os.path.join(a.root, "clips", "*", "meta.json"))):
    meta = json.load(open(mp))
    vid = meta["id"]
    if (vid in held) != a.heldout or vid in done:
        continue
    panels = [p["box_src"] for p in meta["panels"]]
    caps = {}
    rows = []
    for ei, ev in enumerate(meta["events"]):
        for off in a.offsets:
            t = ev["start"] + off
            clip = next((c for c in meta["clips"] if c["src_start"] <= t < c["src_end"]), None)
            if clip is None:
                continue
            cap = caps.setdefault(clip["file"], cv2.VideoCapture(os.path.join(os.path.dirname(mp), clip["file"])))
            cap.set(cv2.CAP_PROP_POS_MSEC, (t - clip["src_start"]) * 1000)
            ok, fr = cap.read()
            if not ok:
                continue
            res = det(fr, conf=a.conf, verbose=False)[0]
            if res.obb is None:
                continue
            for k, (q, c, cl) in enumerate(zip(res.obb.xyxyxyxy.cpu().numpy(),
                                               res.obb.conf.cpu().numpy(),
                                               res.obb.cls.cpu().numpy().astype(int))):
                cx, cy = q.mean(0)
                if any(x0 <= cx <= x1 and y0 <= cy <= y1 for x0, y0, x1, y1 in panels):
                    continue      # the spotlight render itself, not a table card
                if res.names.get(int(cl)) == "card_back":
                    # recognize.py returns these as face-down without embedding; mining them
                    # anyway put 21,137 card backs in the pool, where they matched whichever
                    # gallery entry carried a back image and then Raging Cloudian's swirl.
                    continue
                up = _rectify(fr, q)
                if min(up.shape[:2]) < 24:
                    continue
                fn = f"{vid}_e{ei:03d}_t{int(off):02d}_{k}.jpg"
                cv2.imwrite(os.path.join(a.out, fn), up, [cv2.IMWRITE_JPEG_QUALITY, 92])
                rows.append({"id": vid, "event": ei, "card": ev["card"], "t": round(t, 2), "file": fn,
                             "quad": q.round(1).tolist(), "conf": round(float(c), 3),
                             "cls": res.names.get(int(cl))})
    for cap in caps.values():
        cap.release()
    with open(rows_path, "a") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    print(vid, len(meta["events"]), "events", len(rows), "crops", flush=True)
