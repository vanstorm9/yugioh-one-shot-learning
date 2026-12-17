#!/usr/bin/env python3
"""Label the crops the recogniser currently fails on, using temporal evidence instead of its own confidence.

The spotlight filter in pseudo_label_mined.py keeps a crop only when the recogniser's top-1 already
equals the spotlight card, so the training set is exactly the crops the model already gets right and
every hard crop (small, motion-blurred, hand-occluded, glared) is discarded. The model cannot learn
from its failures because its failures are excluded by construction.

Here a card is tracked across frames. Once a track latches a locked identity -- `--lock-confirm`
agreeing reads that each cleared the calibrated gate -- that identity is propagated to *every* crop of
the same track, including the frames the gate rejected. Those rejected frames are the hard positives:
correctly labelled, and currently unlearnable.

Two things keep this from re-confirming the model's own mistakes:
  * a lock needs several agreeing gate-passing reads, not one confident frame (a single misread held a
    wrong name for 445 frames in live testing, which is what --lock-confirm exists to stop);
  * a track whose confident reads disagree is dropped entirely rather than resolved by majority.

Unlike the spotlight filter this also labels the *other* cards on the mat, not just the one the
broadcast announced, so coverage is not capped at one card per event.

  python mine_hard_positives.py --ckpt savedModels/dino_lora_broadcast_r4.pth \
      --index savedModels/dino_index_b6.faiss --meta savedModels/dino_meta_b6.json --whiten
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np

from recognize import CardRecognizer, _card_key, _card_shaped, _iou, _rectify

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=os.path.expanduser("~/data/yt_tournament"))
ap.add_argument("--out", default=os.path.expanduser("~/data/yt_tournament/hard"))
ap.add_argument("--detector", default="savedModels/detector_obb_round2.pt")
ap.add_argument("--ckpt", required=True)
ap.add_argument("--index", required=True)
ap.add_argument("--meta", required=True)
ap.add_argument("--whiten", action="store_true")
ap.add_argument("--conf", type=float, default=0.3)
ap.add_argument("--stride", type=int, default=3, help="run on every Nth frame")
ap.add_argument("--lock-confirm", type=int, default=4,
                help="agreeing gate-passing reads before a track's identity is trusted")
ap.add_argument("--min-track", type=int, default=6, help="minimum frames in a track to emit from it")
ap.add_argument("--max-per-track", type=int, default=12,
                help="cap crops emitted per track, so one long-lived card cannot dominate")
ap.add_argument("--videos", nargs="*", help="only these video ids")
ap.add_argument("--limit", type=int, help="stop after this many videos")
a = ap.parse_args()

held = set(open(os.path.join(a.root, "eval", "heldout_all.txt")).read().split())
os.makedirs(a.out, exist_ok=True)
rows_path = os.path.join(a.out, "hard.jsonl")
done = {json.loads(l)["id"] for l in open(rows_path)} if os.path.exists(rows_path) else set()

rec = CardRecognizer(yolo_path=a.detector, index_path=a.index, meta_path=a.meta,
                     lora_checkpoint=a.ckpt, whiten=a.whiten, yolo_conf=a.conf)


def in_panel(cx, cy, panels):
    return any(x0 <= cx <= x1 and y0 <= cy <= y1 for x0, y0, x1, y1 in panels)


def mine_clip(path, panels, vid, ci):
    """Return (rows, stats) for one clip: every crop of every locked track."""
    cap = cv2.VideoCapture(path)
    tracks, rows = [], []
    n_gated = n_shown = 0
    fi = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        fi += 1
        if fi % a.stride:
            continue
        dets = rec.recognize(frame)
        for d in dets:
            if d.get("face_down") or not d.get("predictions"):
                continue
            x1, y1, x2, y2 = d["box"]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if in_panel(cx, cy, panels):          # the broadcast's own card render, not a table card
                continue
            quad = d.get("quad")
            if quad is not None and not _card_shaped(np.float32(quad)):
                continue
            t = max((t for t in tracks if fi - t["seen"] <= 3 * a.stride),
                    key=lambda t: _iou(t["box"], d["box"]), default=None)
            if t is None or _iou(t["box"], d["box"]) <= 0.3:
                t = {"crops": [], "n": 0, "cand": None, "locked": None, "bad": False}
                tracks.append(t)
            t["box"], t["seen"] = d["box"], fi
            key = _card_key(d["predictions"][0]["card_name"])
            passed = bool(d.get("show", True))
            if passed:
                n_shown += 1
                if t["cand"] == key:
                    t["n"] += 1
                else:
                    # Disagreement among gate-passing reads: refuse the track rather than vote.
                    if t["n"] >= a.lock_confirm:
                        t["bad"] = True
                    t["cand"], t["n"] = key, 1
                if t["n"] >= a.lock_confirm:
                    t["locked"] = key
            else:
                n_gated += 1
            up = _rectify(frame, np.float32(quad)) if quad is not None else frame[y1:y2, x1:x2]
            if min(up.shape[:2]) >= 24:
                t["crops"].append({"frame": fi, "img": up, "sim": round(float(
                    d["predictions"][0].get("score", 0.0)), 4), "gated": not passed})
    cap.release()

    for ti, t in enumerate(tracks):
        if t["bad"] or not t["locked"] or len(t["crops"]) < a.min_track:
            continue
        # Prefer the crops the gate rejected -- those are the ones training has never seen.
        crops = sorted(t["crops"], key=lambda c: (not c["gated"], c["sim"]))[:a.max_per_track]
        for c in crops:
            fn = f"{vid}_c{ci:03d}_t{ti:03d}_f{c['frame']:06d}.jpg"
            cv2.imwrite(os.path.join(a.out, fn), c["img"], [cv2.IMWRITE_JPEG_QUALITY, 92])
            rows.append({"id": vid, "clip": ci, "track": ti, "card": t["locked"], "file": fn,
                         "sim": c["sim"], "gated": c["gated"], "frame": c["frame"]})
    return rows, (n_shown, n_gated, len(tracks))


n_done = 0
for mp in sorted(glob.glob(os.path.join(a.root, "clips", "*", "meta.json"))):
    meta = json.load(open(mp))
    vid = meta["id"]
    if vid in held or vid in done:
        continue
    if a.videos and vid not in a.videos:
        continue
    if a.limit and n_done >= a.limit:
        break
    panels = [p["box_src"] for p in meta["panels"]]
    all_rows, shown = [], [0, 0, 0]
    for ci, clip in enumerate(meta["clips"]):
        p = os.path.join(os.path.dirname(mp), clip["file"])
        if not os.path.exists(p):
            continue
        r, (ns, ng, nt) = mine_clip(p, panels, vid, ci)
        all_rows += r
        shown[0] += ns
        shown[1] += ng
        shown[2] += nt
    hard = sum(1 for r in all_rows if r["gated"])
    with open(rows_path, "a") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in all_rows)
    print(f"{vid}: {len(all_rows)} labelled ({hard} hard), {shown[2]} tracks, "
          f"gate passed {shown[0]} / rejected {shown[1]}, "
          f"cards {len({r['card'] for r in all_rows})}", flush=True)
    n_done += 1
