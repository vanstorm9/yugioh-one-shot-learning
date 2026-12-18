#!/usr/bin/env python3
"""Find the gate that recognises the most cards without admitting noise.

The shipped gate is (sim>=0.40) OR (sim>=0.25 AND gap_ratio>=0.80), but measured median
similarity on real footage is 0.20-0.42, i.e. most detections sit *below* the primary
threshold and abstain. On the WCS Paris frame only 2 of 8 detected cards were labelled.
Raising coverage is only worth it if the extra labels are right, and these crops have no
ground truth, so correctness is scored by temporal agreement instead: one physical card
stays in its zone for seconds, so box-matched detections in consecutive sampled frames
should carry the same name. A threshold that admits real matches keeps agreement high; one
that admits attractors (the Diana-the-Light-Spirit / Kageningen / Wetlands groups seen in
mining) drives it down, because noise disagrees with itself.

One GPU pass with the gate disabled records every detection, then thresholds are swept
offline -- so the cost is one pass, not one per candidate gate.

  python sweep_gate.py --clips <dir-or-glob> --limit 8 --out sweep.json
"""
import argparse
import collections
import glob
import itertools
import json
import os

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--clips', default=os.path.expanduser(
    '~/data/yt_tournament/footage_splits/val'), help='dir of videos, or a glob')
ap.add_argument('--index', default='savedModels/dino_index_b6.faiss')
ap.add_argument('--meta', default='savedModels/dino_meta_b6.json')
ap.add_argument('--ckpt', default='savedModels/dino_lora_broadcast_r4.pth')
ap.add_argument('--yolo', default='savedModels/detector_obb_round8.pt')
ap.add_argument('--stride-s', type=float, default=1.0)
ap.add_argument('--limit', type=int, default=8, help='clips to probe')
ap.add_argument('--max-frames', type=int, default=40)
ap.add_argument('--whiten', action='store_true', default=True)
ap.add_argument('--out', default='sweep_gate.json')
a = ap.parse_args()

SIM_GRID = [0.18, 0.20, 0.22, 0.25, 0.28, 0.30, 0.33, 0.36, 0.40]
RATIO_GRID = [0.0, 0.40, 0.55, 0.70, 0.80]


def iou(b1, b2):
    ax1, ay1, ax2, ay2 = b1
    bx1, by1, bx2, by2 = b2
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / max(1e-6, ua)


def collect(rec, path, stride_s, max_frames):
    """[(frame_idx, box, top1, sim, gap_ratio, height)] for every non-face-down detection."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(1e-6, fps)
    rows, t, fi = [], 0.0, 0
    while t < dur and fi < max_frames:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, fr = cap.read()
        if not ok:
            break
        for d in rec.recognize(fr):
            if d.get('face_down'):
                continue
            preds = d.get('predictions') or []
            if not preds:
                continue
            top1 = preds[0][0] if isinstance(preds[0], (list, tuple)) else preds[0]
            x1, y1, x2, y2 = d['box']
            rows.append((fi, (float(x1), float(y1), float(x2), float(y2)), str(top1),
                         float(d.get('sim') or 0.0),
                         float((d.get('conf') or {}).get('gap_ratio') or 0.0),
                         float(y2 - y1)))
        fi += 1
        t += stride_s
    cap.release()
    return rows


def score(rows, sim_t, ratio_t):
    """(coverage, agreement, n_admitted) for one candidate gate."""
    admitted = [r for r in rows if r[3] >= sim_t and r[4] >= ratio_t]
    cov = len(admitted) / max(1, len(rows))
    by_frame = collections.defaultdict(list)
    for r in admitted:
        by_frame[r[0]].append(r)
    pairs = agree = 0
    for fi in sorted(by_frame):
        for r in by_frame[fi]:
            for q in by_frame.get(fi + 1, []):
                if iou(r[1], q[1]) >= 0.5:
                    pairs += 1
                    agree += r[2] == q[2]
                    break
    return cov, (agree / pairs if pairs else float('nan')), len(admitted), pairs


def main():
    from recognize import CardRecognizer

    vids = sorted(glob.glob(a.clips) if any(c in a.clips for c in '*?[')
                  else [os.path.join(dp, f) for dp, _, fs in os.walk(a.clips)
                        for f in sorted(fs) if f.lower().endswith(('.mp4', '.mkv', '.mov'))])
    vids = vids[:a.limit]
    if not vids:
        raise SystemExit(f'no videos matched {a.clips}')

    rec = CardRecognizer(index_path=a.index, meta_path=a.meta, lora_ckpt=a.ckpt,
                         yolo_path=a.yolo, whiten=a.whiten, gate_enabled=False)
    rows = []
    for i, v in enumerate(vids, 1):
        got = collect(rec, v, a.stride_s, a.max_frames)
        rows += got
        print(f'[{i}/{len(vids)}] {os.path.basename(v)[:46]:46s} {len(got):5d} detections',
              flush=True)
    if not rows:
        raise SystemExit('no detections')

    sims = np.array([r[3] for r in rows])
    print(f'\n{len(rows)} detections | sim p10={np.percentile(sims, 10):.3f} '
          f'p50={np.percentile(sims, 50):.3f} p90={np.percentile(sims, 90):.3f}')

    base_c, base_a, base_n, _ = score(rows, 0.40, 0.0)
    print(f'\nshipped primary arm (sim>=0.40): coverage={base_c:.3f} agreement={base_a:.3f}\n')
    print(f'{"sim":>6s} {"ratio":>6s} {"coverage":>9s} {"agreement":>10s} {"n":>7s} {"pairs":>7s}')
    out = []
    for st, rt in itertools.product(SIM_GRID, RATIO_GRID):
        cov, ag, n, pr = score(rows, st, rt)
        out.append({'sim': st, 'ratio': rt, 'coverage': cov, 'agreement': ag,
                    'n': n, 'pairs': pr})
        flag = ''
        if cov > base_c and ag >= base_a - 0.02:
            flag = '  <- more coverage, agreement held'
        print(f'{st:6.2f} {rt:6.2f} {cov:9.3f} {ag:10.3f} {n:7d} {pr:7d}{flag}')

    with open(a.out, 'w') as fh:
        json.dump({'index': a.index, 'ckpt': a.ckpt, 'n_detections': len(rows),
                   'baseline': {'coverage': base_c, 'agreement': base_a},
                   'grid': out}, fh, indent=2)
    print(f'\nwrote {a.out}')


if __name__ == '__main__':
    main()
