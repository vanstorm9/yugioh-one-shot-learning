#!/usr/bin/env python3
"""
Weak-label eval of the full recognizer on YouTube tournament clips.

Each spotlight event from build_youtube_dataset.py says "card X was played by the player on this
side, at this time". We don't know where X sits on the table, so an event scores a hit if any
detection on the owner's half, in frames from shortly before to shortly after the spotlight, is
recognised as X. It is a looser test than crop-level eval (it can't tell which detection was X),
but it runs on real tournament footage with labels that were checked against the broadcast.

The spotlight panels are blacked out first: the recognizer must not read the clean overlay render.

Usage:
  python eval_youtube_weak.py --all
  python eval_youtube_weak.py --ids ax8AUgBOhQw --lora-checkpoint savedModels/dino_lora_holdout.pth
"""

import argparse
import glob
import hashlib
import json
import os
import subprocess
import time

import numpy as np

from recognize import (
    INDEX_PATH,
    LORA_CKPT,
    META_PATH,
    YOLO_WEIGHTS,
    CardRecognizer,
    _card_key,
)

ap = argparse.ArgumentParser()
ap.add_argument("--ids", nargs="*", default=[])
ap.add_argument("--ids-file", help="one video id per line (ids can start with '-', which --ids can't take)")
ap.add_argument("--all", action="store_true")
ap.add_argument("--root", default=os.path.expanduser("~/data/yt_tournament"))
ap.add_argument("--pre", type=float, default=2.0, help="seconds before the spotlight to sample")
ap.add_argument("--post", type=float, default=15.0, help="seconds after the spotlight ends to sample")
ap.add_argument("--every", type=float, default=2.0, help="sample one frame per this many seconds")
ap.add_argument("--max-events", type=int, default=0, help="per video, 0 = all")
ap.add_argument("--lora-checkpoint", default=LORA_CKPT)
ap.add_argument("--yolo", default=YOLO_WEIGHTS, help="detector weights (default: recognize.py's)")
ap.add_argument("--index", default=INDEX_PATH)
ap.add_argument("--meta", default=META_PATH)
ap.add_argument("--no-gate", action="store_true", help="score raw predictions, ignoring the abstain gate")
ap.add_argument("--splits", nargs="*", default=["val", "test"],
                help="only score videos in these detector splits (train/val/test); [] = all videos")
ap.add_argument("--tag", default="")
ap.add_argument("--history", default="eval_history.jsonl")
args = ap.parse_args()


STATE = "detection_stream/state.json"


def split_for(vid):
    """Same video-level split the detector stream uses, so a detector trained on YouTube
    frames is never scored here on a video it trained on (stream_detector_data.split_for)."""
    if os.path.exists(STATE):
        with open(STATE) as fh:
            known = json.load(fh).get("videos", {})
        if vid in known:
            return known[vid]["split"]
    overrides = {"ax8AUgBOhQw": "val", "SbgsbWSGvg0": "val"}
    if vid in overrides:
        return overrides[vid]
    h = int(hashlib.md5(vid.encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else "val" if h < 85 else "test"


# Digital broadcasts (on-screen renders, not physical cards); also excluded by the detector stream.
EXCLUDE = {"v9W48S_EXN0"}


def frames_at(path, a, b, every, W, H):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", f"{max(0, a):.2f}", "-to", f"{b:.2f}", "-i", path,
                          "-vf", f"fps=1/{every}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def eval_video(vid, rec):
    vdir = os.path.join(args.root, "clips", vid)
    with open(os.path.join(vdir, "meta.json")) as fh:
        meta = json.load(fh)
    W, H = meta["src_res"]
    two_sided = len(meta["panels"]) == 2
    events = meta["events"][:args.max_events] if args.max_events else meta["events"]
    rows = []
    for ei, e in enumerate(events):
        clip = next((c for c in meta["clips"] if c["src_start"] <= e["start"] <= c["src_end"]), None)
        if clip is None:
            continue
        t0 = clip["src_start"]
        fr = frames_at(os.path.join(vdir, clip["file"]), e["start"] - args.pre - t0,
                       min(e["end"] + args.post, clip["src_end"]) - t0, args.every, W, H).copy()
        for p in meta["panels"]:
            x0, y0, x1, y1 = (int(v) for v in p["box_src"])
            fr[:, max(0, y0 - 10):y1 + 10, max(0, x0 - 10):x1 + 10] = 0
        side = None
        if two_sided:
            px = (meta["panels"][e["panel"]]["box_src"][0] + meta["panels"][e["panel"]]["box_src"][2]) / 2
            side = "left" if px < W / 2 else "right"
        target = _card_key(e["card"])
        n_det = n_owner = 0
        hit1 = hitk = False
        for f in fr:
            for d in rec.recognize(f):
                n_det += 1
                cx = (d["box"][0] + d["box"][2]) / 2
                if side is not None and (cx < W / 2) != (side == "left"):
                    continue
                n_owner += 1
                if not args.no_gate and not d.get("show", True):
                    continue
                keys = [_card_key(p["card_name"]) for p in d["predictions"]]
                hit1 |= bool(keys) and keys[0] == target
                hitk |= target in keys
        rows.append({"id": vid, "event": ei, "card": e["card"], "frames": len(fr), "dets": n_det,
                     "owner_dets": n_owner, "hit1": hit1, "hitk": hitk})
    return meta, rows


def main():
    ids = list(args.ids)
    if args.ids_file:
        with open(args.ids_file) as fh:
            ids += [line.strip() for line in fh if line.strip()]
    if args.all:
        ids += sorted(os.path.basename(os.path.dirname(p))
                      for p in glob.glob(os.path.join(args.root, "clips", "*", "meta.json")))
    rec = CardRecognizer(yolo_path=args.yolo, index_path=args.index, meta_path=args.meta,
                         lora_checkpoint=args.lora_checkpoint or None)
    out_dir = os.path.join(args.root, "eval")
    os.makedirs(out_dir, exist_ok=True)
    all_rows, per_video = [], []
    ids = [v for v in dict.fromkeys(ids) if v not in EXCLUDE and (not args.splits or split_for(v) in args.splits)]
    print(f"scoring {len(ids)} videos in splits {args.splits or 'all'}", flush=True)
    for vid in ids:
        _, rows = eval_video(vid, rec)
        if not rows:
            continue
        all_rows += rows
        n = len(rows)
        s = {"video": vid, "events": n, "hit1_pct": round(100 * sum(r["hit1"] for r in rows) / n, 1),
             "hitk_pct": round(100 * sum(r["hitk"] for r in rows) / n, 1),
             "events_with_owner_det_pct": round(100 * sum(r["owner_dets"] > 0 for r in rows) / n, 1)}
        per_video.append(s)
        print(json.dumps(s), flush=True)
    with open(os.path.join(out_dir, f"weak_events_{args.tag or 'default'}.jsonl"), "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in all_rows)
    n = max(1, len(all_rows))
    summary = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "tag": args.tag or "youtube-weak",
               "set": "youtube_weak", "index": args.index, "lora": args.lora_checkpoint or "", "yolo": args.yolo,
               "videos": len(per_video), "events": len(all_rows), "top_k": rec.top_k, "gate": not args.no_gate,
               "splits": args.splits,
               "hit1_pct": round(100 * sum(r["hit1"] for r in all_rows) / n, 2),
               "hitk_pct": round(100 * sum(r["hitk"] for r in all_rows) / n, 2),
               "events_with_owner_det_pct": round(100 * sum(r["owner_dets"] > 0 for r in all_rows) / n, 2),
               "per_video": per_video}
    print(json.dumps({k: v for k, v in summary.items() if k != "per_video"}))
    with open(args.history, "a") as fh:
        fh.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
