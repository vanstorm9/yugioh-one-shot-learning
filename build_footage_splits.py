#!/usr/bin/env python3
"""Split every video under final-footage/clean across train / val / test, then mine crops.

Every source video is represented in all three splits, so no split is missing a venue, a
camera or a print language. But the unit assigned to a split is a whole contiguous clip, not
an individual frame: a card sits in one zone for many seconds, so frames sampled a few
seconds apart are near-duplicates of each other. Scattering frames at random would put a
card's 14:02 crop in train and its 14:06 crop in test and score the pair as generalisation.
That inflated test number is the exact failure we are trying to fix -- r10 reached 99.0% on
the trainer's own synthetic metric and 76.0% on real footage -- so the split is by clip.

Sources whose footage is a single file (the AR and webcam recordings) have no clips, so they
are cut into contiguous time windows and the windows are assigned instead; same guarantee.

  python build_footage_splits.py --out ~/data/yt_tournament/footage_splits
  python build_footage_splits.py --out ~/data/yt_tournament/footage_splits --mine --every 4
"""
import argparse
import collections
import json
import os
import random
import re

CLEAN = ("/Users/anthonyl/Documents/Programming/github/p-projects/"
         "yugioh-one-shot-learning/final-footage/clean")
VIDEO_EXT = ('.mp4', '.mkv', '.webm', '.mov')
# <source>_c<NN>_t<seconds>.mp4 -- the cutter's naming, so the source is recoverable.
CLIP_RE = re.compile(r'^(?P<src>.+)_c(?P<idx>\d+)_t(?P<start>\d+)$')

ap = argparse.ArgumentParser()
ap.add_argument('--clean', default=CLEAN)
ap.add_argument('--out', default=os.path.expanduser('~/data/yt_tournament/footage_splits'))
ap.add_argument('--ratios', default='0.70,0.15,0.15', help='train,val,test by clip count')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--windows', type=int, default=6,
                help='time windows to cut a clip-less source into')
ap.add_argument('--mine', action='store_true', help='also detect and write crops per split')
ap.add_argument('--every', type=float, default=4.0, help='seconds between sampled frames')
ap.add_argument('--detector', default='savedModels/detector_obb_round8.pt')
ap.add_argument('--conf', type=float, default=0.50)
ap.add_argument('--min-size', type=int, default=48)
ap.add_argument('--max-frames-per-clip', type=int, default=0)
a = ap.parse_args()

SPLITS = ('train', 'val', 'test')


def discover(root):
    """source id -> [(path, clip_index, start_s)], clip_index None when the source is one file."""
    srcs = collections.defaultdict(list)
    for dirpath, _, files in os.walk(root):
        for fn in sorted(files):
            if not fn.lower().endswith(VIDEO_EXT):
                continue
            stem = os.path.splitext(fn)[0]
            p = os.path.join(dirpath, fn)
            m = CLIP_RE.match(stem)
            if m:
                srcs[m.group('src')].append((p, int(m.group('idx')), int(m.group('start'))))
            else:
                srcs[stem].append((p, None, 0))
    return {k: sorted(v, key=lambda e: (e[1] is None, e[1], e[2])) for k, v in srcs.items()}


def allocate(n, ratios):
    """Split n units into three counts, giving val and test at least one whenever n >= 3."""
    if n == 0:
        return [0, 0, 0]
    if n < 3:
        return [n, 0, 0]
    counts = [max(1, int(round(n * r))) for r in ratios]
    while sum(counts) > n:                       # trim the largest first
        counts[counts.index(max(counts))] -= 1
    while sum(counts) < n:
        counts[0] += 1
    return counts


def main():
    ratios = [float(x) for x in a.ratios.split(',')]
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise SystemExit(f'ratios must sum to 1, got {ratios}')
    os.makedirs(a.out, exist_ok=True)

    srcs = discover(a.clean)
    if not srcs:
        raise SystemExit(f'no videos under {a.clean}')
    rng = random.Random(a.seed)
    plan = {s: [] for s in SPLITS}

    for src in sorted(srcs):
        units = srcs[src]
        if len(units) == 1 and units[0][1] is None:
            # One file: assign contiguous time windows so every split still sees this source.
            path = units[0][0]
            units = [(path, w, w) for w in range(a.windows)]
            windowed = True
        else:
            windowed = False
        order = list(units)
        rng.shuffle(order)
        counts = allocate(len(order), ratios)
        at = 0
        for split, k in zip(SPLITS, counts):
            for path, idx, start in order[at:at + k]:
                plan[split].append({'source': src, 'file': path, 'unit': idx,
                                    'start_s': start,
                                    'window': [idx, a.windows] if windowed else None})
            at += k

    manifest = os.path.join(a.out, 'splits.json')
    with open(manifest, 'w') as fh:
        json.dump({'clean': a.clean, 'seed': a.seed, 'ratios': ratios,
                   'splits': plan}, fh, indent=2)

    print(f'{len(srcs)} source videos -> {sum(len(v) for v in plan.values())} units')
    for s in SPLITS:
        covered = len({e['source'] for e in plan[s]})
        print(f'  {s:5s} {len(plan[s]):4d} units from {covered}/{len(srcs)} sources')
    missing = [s for s in sorted(srcs)
               if any(s not in {e['source'] for e in plan[sp]} for sp in SPLITS)]
    if missing:
        print(f'  NOTE: {len(missing)} sources too short to appear in every split: '
              f'{", ".join(missing[:5])}{"..." if len(missing) > 5 else ""}')
    print(f'wrote {manifest}')

    if a.mine:
        mine(plan)


def mine(plan):
    import cv2
    import numpy as np
    from ultralytics import YOLO
    from recognize import _card_shaped, _rectify

    det = YOLO(a.detector)
    for split in SPLITS:
        cdir = os.path.join(a.out, split, 'crops')
        os.makedirs(cdir, exist_ok=True)
        rows_path = os.path.join(a.out, split, 'crops.jsonl')
        done = set()
        if os.path.exists(rows_path):                      # resume
            done = {json.loads(l)['unit_key'] for l in open(rows_path)}
        n_crops = n_frames = 0
        with open(rows_path, 'a') as fh:
            for e in plan[split]:
                key = f"{e['source']}#{e['unit']}"
                if key in done:
                    continue
                cap = cv2.VideoCapture(e['file'])
                if not cap.isOpened():
                    print(f'  cannot open {e["file"]}', flush=True)
                    continue
                fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(1e-6, fps)
                lo, hi = 0.0, dur
                if e['window']:                            # only this source's own window
                    w, nw = e['window']
                    lo, hi = dur * w / nw, dur * (w + 1) / nw
                t, seen = lo, 0
                while t < hi:
                    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
                    ok, fr = cap.read()
                    if not ok:
                        break
                    seen += 1
                    n_frames += 1
                    res = det(fr, conf=a.conf, verbose=False)[0]
                    if res.obb is not None:
                        quads = res.obb.xyxyxyxy.cpu().numpy()
                        confs = res.obb.conf.cpu().numpy()
                        clss = res.obb.cls.cpu().numpy().astype(int)
                        for k, (q, c, cl) in enumerate(zip(quads, confs, clss)):
                            if res.names.get(int(cl)) == 'card_back':
                                continue
                            if not _card_shaped(np.float32(q)):
                                continue
                            up = _rectify(fr, q)
                            if min(up.shape[:2]) < a.min_size:
                                continue
                            fn = f"{e['source']}_u{e['unit']}_t{int(round(t)):07d}_{k}.jpg"
                            cv2.imwrite(os.path.join(cdir, fn), up,
                                        [cv2.IMWRITE_JPEG_QUALITY, 92])
                            fh.write(json.dumps({
                                'unit_key': key, 'source': e['source'], 'split': split,
                                'file': fn, 't': round(t, 2), 'h': up.shape[0],
                                'conf': round(float(c), 3)}) + '\n')
                            n_crops += 1
                    if a.max_frames_per_clip and seen >= a.max_frames_per_clip:
                        break
                    t += a.every
                cap.release()
                fh.flush()
        print(f'{split}: {n_frames} frames -> {n_crops} crops', flush=True)


if __name__ == '__main__':
    main()
