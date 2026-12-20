#!/usr/bin/env python3
"""
Real card crops per capture domain, cut exactly the way inference cuts them.

`recognize.py` feeds the recogniser `_rectify(frame, quad)` — a tight upright warp of an
OBB detection, no padding. This mines the same thing from real footage so an augmentation
render can be compared against the real distribution it is meant to imitate.

Three domains, kept separate because their optics differ (broadcast cameras vs one overhead
webcam):

  tournament  YCS / remote-duel broadcasts (tournament-footage, final-footage/clean/*clips)
  duel        the duel-engine capture session (recordings/duel_*_clean.mp4)
  webcam      the live overhead webcam sessions (recordings/live_*_clean.mp4)

Only `_clean` recordings are read: the annotated siblings have overlay graphics burnt in.
Only the detector's `card` class is kept, so face-down backs — which the augmenter never
renders — stay out of the reference distribution.

Crops are written as PNG. Writing JPEG here would stamp the reference with a compression
artifact the real footage does not have, and the tuner would then match its own artifact.

  python build_crop_banks.py --domain webcam duel tournament
  python build_crop_banks.py --domain webcam --per-domain 3000
"""
import argparse
import glob
import json
import os
import random

import cv2
import numpy as np

from recognize import _rectify

ROOT = os.path.expanduser("~/data/aug_match")

# Globs are resolved against the repo root. Each domain lists its capture sources.
DOMAINS = {
    "tournament": [
        "tournament-footage/*.mp4",
        "final-footage/clean/tournament_clips/*.mp4",
        "final-footage/clean/houston_clips/*.mp4",
    ],
    "duel": [
        "recordings/duel_*_clean.mp4",
        "final-footage/clean/duel_*_clean.mp4",
    ],
    "webcam": [
        "recordings/live_*_clean.mp4",
        "final-footage/clean/live_*_clean.mp4",
    ],
}


def _sources(domain):
    """Deduplicate by realpath: final-footage/clean mirrors some of recordings/."""
    seen, out = set(), []
    for pat in DOMAINS[domain]:
        for p in sorted(glob.glob(pat)):
            rp = os.path.realpath(p)
            if rp not in seen:
                seen.add(rp)
                out.append(p)
    return out


def mine(domain, per_domain, detector, conf, min_side, seed, stride_s):
    from ultralytics import YOLO

    out_dir = os.path.join(ROOT, "real", domain)
    os.makedirs(out_dir, exist_ok=True)
    det = YOLO(detector)
    names = det.names
    card_cls = [i for i, n in names.items() if n == "card"]
    if not card_cls:
        raise SystemExit(f"detector has no 'card' class, only {names}")
    card_cls = set(card_cls)

    vids = _sources(domain)
    if not vids:
        raise SystemExit(f"no footage matched for {domain}: {DOMAINS[domain]}")
    # Spread the budget over clips so one long video cannot dominate the domain.
    per_vid = max(1, per_domain // len(vids))
    rng = random.Random(seed)
    rows, kept = [], 0

    for vi, vp in enumerate(vids):
        cap = cv2.VideoCapture(vp)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if n <= 0:
            cap.release()
            continue
        step = max(1, int(round(fps * stride_s)))
        frames = list(range(0, n, step))
        rng.shuffle(frames)
        got = 0
        for fi in frames:
            if got >= per_vid:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, fr = cap.read()
            if not ok:
                continue
            res = det(fr, conf=conf, verbose=False)[0]
            if res.obb is None or len(res.obb) == 0:
                continue
            quads = res.obb.xyxyxyxy.cpu().numpy()
            confs = res.obb.conf.cpu().numpy()
            clss = res.obb.cls.cpu().numpy().astype(int)
            for k, (q, c, cl) in enumerate(zip(quads, confs, clss)):
                if cl not in card_cls:
                    continue            # face-down back: the augmenter renders faces only
                up = _rectify(fr, q)
                h, w = up.shape[:2]
                if min(h, w) < min_side:
                    continue
                ar = h / max(w, 1)
                if not 1.05 < ar < 2.2:
                    continue            # a card is ~1.46:1; anything else is a bad box
                fn = f"{domain}_{vi:03d}_{fi:07d}_{k}.png"
                cv2.imwrite(os.path.join(out_dir, fn), up)
                rows.append({"domain": domain, "file": fn, "video": vp, "frame": fi,
                             "h": h, "w": w, "conf": round(float(c), 3)})
                got += 1
                kept += 1
                if got >= per_vid:
                    break
        cap.release()
        print(f"  [{domain}] {os.path.basename(vp)}: {got} crops ({kept} total)", flush=True)

    with open(os.path.join(ROOT, "real", f"{domain}.jsonl"), "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    hs = np.array([r["h"] for r in rows]) if rows else np.zeros(1)
    print(f"[{domain}] {kept} crops from {len(vids)} videos; "
          f"card height px p10/p50/p90 = {np.percentile(hs, 10):.0f}/"
          f"{np.percentile(hs, 50):.0f}/{np.percentile(hs, 90):.0f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", nargs="+", default=list(DOMAINS), choices=list(DOMAINS))
    ap.add_argument("--per-domain", type=int, default=2500)
    ap.add_argument("--detector", default="savedModels/detector_obb_round8.pt")
    ap.add_argument("--conf", type=float, default=0.35,
                    help="kept low on purpose; conf is recorded per crop and the reference "
                         "distribution is filtered at load time (tune_broadcast_aug.MIN_CONF)")
    ap.add_argument("--min-side", type=int, default=24,
                    help="matches mine_broadcast_crops.py, so banks stay comparable")
    ap.add_argument("--stride-s", type=float, default=0.5,
                    help="seconds between candidate frames")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    for d in a.domain:
        mine(d, a.per_domain, a.detector, a.conf, a.min_side, a.seed, a.stride_s)
