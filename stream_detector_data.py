#!/usr/bin/env python3
"""
Stream newly processed YouTube videos (and the local webcam clips) into
detector train / val / test splits while training runs.

A video is ready once ~/data/yt_tournament/processed.jsonl lists it with
status "ok"; its clips are then in clips/<id>/. Each video goes to exactly one
split (hash of its id, or SPLIT_OVERRIDES), so frames never leak across
splits. Frames are sampled every --every seconds and near-duplicates dropped.

  train      pseudo-labelled by --teacher: boxes at conf >= LABEL_CONF become
             labels; detections in [MASK_CONF, LABEL_CONF) are greyed out so an
             unsure card is not taught as background.
  val, test  copied with proposals for human review (label_detval.py
             propose/apply with OUT pointed at the split). Webcam train frames
             are reviewed the same way, in cam_train/.

  python stream_detector_data.py ingest --teacher <best.pt>            # one pass
  python stream_detector_data.py ingest --teacher <best.pt> --watch 600
  python stream_detector_data.py relabel --teacher <best.pt>           # new teacher
"""
import os
import sys
import glob
import json
import time
import hashlib
import argparse

import cv2
import numpy as np

YT        = os.path.expanduser("~/data/yt_tournament")
OUT       = "./detection_stream"
STATE     = os.path.join(OUT, "state.json")
LABEL_CONF = 0.50
MASK_CONF  = 0.05
# Tuned on the reviewed val frames (DIARY 2026-10-30): real cards cover <= 8% of
# a frame, while the teacher boxes whole playmats and overlays as one "card".
MAX_AREA   = 0.15
# A frame with more unsure (UNSURE_CONF..LABEL_CONF) than confident detections
# is one the teacher mostly misses; skipping it halves cards taught as background.
UNSURE_CONF = 0.15
MAX_UNSURE  = 1.0
SPLITS    = (("train", 70), ("val", 85), ("test", 100))   # cumulative percent
# Videos with frames already in detection_val stay in val. The webcam sessions
# test1.mp4 and test-vid/0.mp4 share a frame count, so they are kept together.
SPLIT_OVERRIDES = {"ax8AUgBOhQw": "val", "SbgsbWSGvg0": "val",
                   "cam_test-vid_1": "val", "cam_test0": "train", "cam_test1": "train",
                   "cam_test-vid_0": "train"}
WEBCAM    = {"cam_test0": "test0.mp4", "cam_test1": "test1.mp4",
             "cam_test-vid_0": "test-vid/0.mp4", "cam_test-vid_1": "test-vid/1.mp4"}
MAX_FRAMES = {"train": 120, "val": 12, "test": 12}         # per video
# Digital-simulator broadcasts that got past discovery: on-screen renders, not
# physical cards. Skipped rather than trained on.
EXCLUDE   = {"v9W48S_EXN0"}
# Neither detector pseudo-labels webcam close-ups cleanly (both box screens,
# keyboards and furniture), so webcam train frames go to cam_train/ for review.
CAM_TRAIN_FRAMES = 12


def split_for(vid):
    if vid in SPLIT_OVERRIDES:
        return SPLIT_OVERRIDES[vid]
    if vid.startswith("cam_"):
        return "train"
    h = int(hashlib.md5(vid.encode()).hexdigest(), 16) % 100
    return next(name for name, upto in SPLITS if h < upto)


def ready_videos():
    path = os.path.join(YT, "processed.jsonl")
    vids = []
    if os.path.exists(path):
        for line in open(path):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue    # the writer may be mid-line
            if row.get("status") == "ok" and os.path.isdir(os.path.join(YT, "clips", row["id"])):
                vids.append(row["id"])
    return vids


def video_sources(vid):
    if vid in WEBCAM:
        return [WEBCAM[vid]]
    return sorted(glob.glob(os.path.join(YT, "clips", vid, "clip_*.mp4")))


def sample_frames(paths, every, limit):
    """Yield (tag, frame) spread evenly over all clips, skipping near-duplicates.

    Candidates sit every `every` seconds; when there are more than `limit` of
    them an even subset is taken, so a capped split still spans the whole video
    rather than its first clip."""
    cands = []
    for path in paths:
        cap = cv2.VideoCapture(path)
        step = max(1, int((cap.get(cv2.CAP_PROP_FPS) or 30) * every))
        cands += [(path, f) for f in range(step // 2, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), step)]
    if len(cands) > limit:
        cands = [cands[i] for i in np.linspace(0, len(cands) - 1, limit).astype(int)]
    last = None
    caps = {}
    for path, f in cands:
        cap = caps.setdefault(path, cv2.VideoCapture(path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            continue
        thumb = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (64, 36)).astype(np.float32)
        if last is not None and np.abs(thumb - last).mean() < 4:
            continue
        last = thumb
        clip = os.path.splitext(os.path.basename(path))[0]
        yield f"{clip}_{f:06d}", img


def _obb_norm(q, w, h):
    """Normalise a 4x2 oriented box, keeping it a rectangle.

    Clipping corners per-coordinate is not a rigid move: it drags one corner sideways
    and the quad stops being a rectangle, so ultralytics re-fits a wrong angle and size
    from it. For a box that runs off the frame, fall back to the axis-aligned box of
    the visible part, which is still a rectangle.
    """
    p = q / np.float32([w, h])
    if (p < 0).any() or (p > 1).any():
        c = np.clip(p, 0, 1)
        (x1, y1), (x2, y2) = c.min(axis=0), c.max(axis=0)
        p = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    return p


def pseudo_label(model, img):
    """Teacher labels for one frame. Returns (masked image, label lines) or None."""
    h, w = img.shape[:2]
    r = model(img, imgsz=1024, conf=MASK_CONF, verbose=False)[0]
    det = r.obb if r.obb is not None else r.boxes
    confs = det.conf.cpu().numpy()
    classes = det.cls.cpu().numpy().astype(int)
    if r.obb is not None:
        quads = det.xyxyxyxy.cpu().numpy()
    else:
        b = det.xyxy.cpu().numpy()
        quads = np.stack([b[:, [0, 1]], b[:, [2, 1]], b[:, [2, 3]], b[:, [0, 3]]], axis=1)
    card_sized = np.array([np.prod(cv2.minAreaRect(np.float32(q))[1]) <= MAX_AREA * w * h
                           for q in quads], bool)
    quads, confs, classes = quads[card_sized], confs[card_sized], classes[card_sized]
    keep = confs >= LABEL_CONF
    if not keep.any():
        return None     # no confident card: likely not gameplay
    if ((confs >= UNSURE_CONF) & ~keep).sum() > MAX_UNSURE * keep.sum():
        return None
    out = img.copy()
    grey = cv2.GaussianBlur(img, (0, 0), 15)
    sure = np.zeros((h, w), np.uint8)
    for q in quads[keep]:
        cv2.fillConvexPoly(sure, np.int32(q), 255)
    for q in quads[~keep]:
        mask = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(mask, np.int32(q), 255)
        mask[sure > 0] = 0      # never paint over a card that is labelled
        out[mask > 0] = grey[mask > 0]
    lines = [f"{c} " + " ".join(f"{v:.6f}" for v in _obb_norm(q, w, h).ravel())
             for q, c in zip(quads[keep], classes[keep])]
    return out, lines


def load_state():
    if os.path.exists(STATE):
        return json.load(open(STATE))
    return {"videos": {}}


def save_state(state):
    tmp = STATE + ".tmp"
    json.dump(state, open(tmp, "w"), indent=1)
    os.replace(tmp, STATE)


def ingest_video(vid, split, model, every):
    if vid.startswith("cam_") and split == "train":
        img_dir = os.path.join(OUT, "cam_train", "images")
        os.makedirs(img_dir, exist_ok=True)
        n = 0
        for tag, img in sample_frames(video_sources(vid), every, CAM_TRAIN_FRAMES):
            cv2.imwrite(os.path.join(img_dir, f"{vid}_{tag}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            n += 1
        return n
    img_dir = os.path.join(OUT, split, "images")
    lbl_dir = os.path.join(OUT, split, "labels")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)
    n = 0
    for tag, img in sample_frames(video_sources(vid), every, MAX_FRAMES[split] * 4):
        stem = f"{vid}_{tag}"
        if split == "train":
            res = pseudo_label(model, img)
            if res is None:
                continue
            img, lines = res
            with open(os.path.join(lbl_dir, f"{stem}.txt"), "w") as f:
                f.write("\n".join(lines) + "\n")
        cv2.imwrite(os.path.join(img_dir, f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        n += 1
        if n >= MAX_FRAMES[split]:
            break
    return n


def ingest(args):
    from ultralytics import YOLO
    model = YOLO(args.teacher)
    while True:
        state = load_state()
        todo = [v for v in list(WEBCAM) + ready_videos()
                if v not in state["videos"] and v not in EXCLUDE]
        for vid in todo:
            split = split_for(vid)
            t0 = time.time()
            n = ingest_video(vid, split, model, args.every)
            state["videos"][vid] = {"split": split, "frames": n, "teacher": args.teacher,
                                    "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
            save_state(state)
            print(f"{vid}: {n} frames -> {split} ({time.time() - t0:.0f}s)", flush=True)
        if not args.watch:
            break
        time.sleep(args.watch)


def relabel(args):
    """Re-run pseudo-labelling of train frames with a newer teacher.

    Masked train images are regenerated from the source videos, so this
    re-ingests every train video from scratch."""
    from ultralytics import YOLO
    model = YOLO(args.teacher)
    state = load_state()
    for d in ("images", "labels"):
        for f in glob.glob(os.path.join(OUT, "train", d, "*")):
            os.remove(f)
    for vid, row in state["videos"].items():
        if row["split"] == "train" and not vid.startswith("cam_"):
            row["frames"] = ingest_video(vid, "train", model, args.every)
            row["teacher"] = args.teacher
            print(f"{vid}: {row['frames']} frames relabelled", flush=True)
    save_state(state)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ingest", "relabel"])
    ap.add_argument("--teacher", required=True, help="OBB detector used for pseudo-labels")
    ap.add_argument("--every", type=float, default=8.0, help="Seconds between sampled frames")
    ap.add_argument("--watch", type=int, default=0, help="Poll interval in seconds; 0 = one pass")
    args = ap.parse_args()
    {"ingest": ingest, "relabel": relabel}[args.cmd](args)
