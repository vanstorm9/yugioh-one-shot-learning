#!/usr/bin/env python3
"""Per-video recognition coverage over a footage directory, without ground-truth labels.

The clips in final-footage/clean carry no card labels, so accuracy cannot be computed on them
directly. These three statistics need no labels and still separate a model that works on a video
from one that does not:

  show_rate   -- share of non-face-down detections that clear the shipped display gate. A card the
                 detector found but the recogniser will not name is a visible product failure.
  sim         -- similarity of the top-1 gallery match. Collapses when a video's optics are off
                 the training distribution even where the gate still passes.
  agree_rate  -- of detections matched across consecutive sampled frames by IoU, the share whose
                 top-1 card name is unchanged. A board card does not change identity between
                 frames, so disagreement is a lower bound on the error rate that needs no labels.

Ranking videos by these finds which conditions the model fails on, which is what picks the next
augmentation or architecture change. It does NOT measure accuracy -- a confidently wrong label
scores perfectly here. Use an adjudicated eval set for that.

Usage:
  python eval_footage_coverage.py --clips 'final-footage/clean/houston_clips/*.mp4' --limit 10
  python eval_footage_coverage.py --index savedModels/dino_index_r9.faiss \
      --meta savedModels/dino_meta_r9.json --ckpt savedModels/dino_lora_broadcast_r9.pth
"""
import argparse
import glob
import json
import os
import statistics
import sys
import time

import cv2

ap = argparse.ArgumentParser()
ap.add_argument('--clips', default='final-footage/clean/houston_clips/*.mp4',
                help='glob of video files')
ap.add_argument('--index', default='./savedModels/dino_index_r9.faiss')
ap.add_argument('--meta',  default='./savedModels/dino_meta_r9.json')
ap.add_argument('--ckpt',  default='./savedModels/dino_lora_broadcast_r9.pth')
ap.add_argument('--yolo',  default='./savedModels/detector_obb_round8.pt')
ap.add_argument('--stride-s', type=float, default=2.0, help='seconds between sampled frames')
ap.add_argument('--limit', type=int, default=0, help='only the first N clips (0 = all)')
ap.add_argument('--max-frames', type=int, default=30, help='cap sampled frames per clip')
ap.add_argument('--whiten', action='store_true',
                help='PCA-whiten the gallery, as the shipped b6 configuration does. This also '
                     'switches the gate to <index>.whiten.calib.json; without it recognize.py '
                     'falls back to DEFAULT_CALIB (sim>=0.7), which is far stricter than the '
                     'validated 0.40 and makes show_rate incomparable between indexes.')
ap.add_argument('--out', default='')
ap.add_argument('--tag', default='')
ap.add_argument('--dump-bucket', default='',
                help='Save crops from this height bucket (e.g. ">160") so the bucket can be eyeballed')
ap.add_argument('--dump-dir', default='')
ap.add_argument('--dump-max', type=int, default=40)
a = ap.parse_args()


def iou(b1, b2):
    ax1, ay1, ax2, ay2 = b1
    bx1, by1, bx2, by2 = b2
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def main():
    from recognize import CardRecognizer
    rec = CardRecognizer(yolo_path=a.yolo, index_path=a.index, meta_path=a.meta,
                         lora_checkpoint=a.ckpt, whiten=a.whiten)
    files = sorted(glob.glob(a.clips))
    if a.limit:
        files = files[:a.limit]
    if not files:
        sys.exit(f'no files matched {a.clips!r}')
    print(f'{len(files)} clips | ckpt={os.path.basename(a.ckpt)} '
          f'index={os.path.basename(a.index)} {a.tag}', flush=True)
    if a.dump_bucket:
        os.makedirs(a.dump_dir, exist_ok=True)

    rows = []
    dumped = [0]
    for n, path in enumerate(files, 1):
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(fps * a.stride_s)))
        det_n = fd_n = show_n = 0
        # Bucketed by on-screen card height, because a 30 px card in a wide room shot carries no
        # resolvable art and abstaining on it is correct, not a failure. Only the >=100 px buckets
        # are in the regime the training crops cover (real crop heights are p25 127 / p50 134).
        buckets = {k: {'n': 0, 'show': 0, 'sims': []} for k in ('<60', '60-100', '100-160', '>160')}
        sims, gates, prev = [], {}, None
        agree = disagree = 0
        t0, f = time.time(), 0
        while f < a.max_frames * step:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, frame = cap.read()
            if not ok:
                break
            dets = rec.recognize(frame)
            cur = []
            for d in dets:
                det_n += 1
                if d.get('face_down'):
                    fd_n += 1
                    continue
                gates[d.get('gate', '?')] = gates.get(d.get('gate', '?'), 0) + 1
                if d.get('show'):
                    show_n += 1
                sims.append(d.get('sim', 0.0))
                bx = d['box']
                h = bx[3] - bx[1]
                key = '<60' if h < 60 else '60-100' if h < 100 else '100-160' if h < 160 else '>160'
                b = buckets[key]
                b['n'] += 1
                b['show'] += 1 if d.get('show') else 0
                b['sims'].append(d.get('sim', 0.0))
                if a.dump_bucket and key == a.dump_bucket and dumped[0] < a.dump_max:
                    x1, y1, x2, y2 = [int(v) for v in bx]
                    sub = frame[max(0, y1):y2, max(0, x1):x2]
                    if sub.size:
                        nm = (d['predictions'][0]['card_name'][:24] if d.get('predictions')
                              else 'none')
                        cv2.imwrite(os.path.join(a.dump_dir,
                                                 f"{dumped[0]:03d}_h{h}_sim{d.get('sim', 0):.2f}"
                                                 f"_{nm}.jpg"), sub)
                        dumped[0] += 1
                name = d['predictions'][0]['card_name'] if d.get('predictions') else None
                cur.append((d['box'], name))
            if prev:
                for box, name in cur:
                    best, bn = 0.0, None
                    for pbox, pname in prev:
                        v = iou(box, pbox)
                        if v > best:
                            best, bn = v, pname
                    if best >= 0.5 and name and bn:
                        if name == bn:
                            agree += 1
                        else:
                            disagree += 1
            prev = cur
            f += step
        cap.release()
        live = det_n - fd_n
        q = sorted(sims)
        row = {
            'clip': os.path.basename(path),
            'frames': f // step, 'det': det_n, 'face_down': fd_n, 'live': live,
            'show_rate': round(show_n / live, 3) if live else None,
            'sim_p25': round(q[len(q) // 4], 3) if q else None,
            'sim_p50': round(statistics.median(q), 3) if q else None,
            'agree_rate': round(agree / (agree + disagree), 3) if (agree + disagree) else None,
            'agree_n': agree + disagree,
            'gates': gates, 'secs': round(time.time() - t0, 1),
            'buckets': {k: {'n': b['n'],
                            'show_rate': round(b['show'] / b['n'], 3) if b['n'] else None,
                            'sim_p50': round(statistics.median(b['sims']), 3) if b['sims'] else None}
                        for k, b in buckets.items()},
        }
        rows.append(row)
        big = row['buckets']['100-160']['n'] + row['buckets']['>160']['n']
        big_show = sum(buckets[k]['show'] for k in ('100-160', '>160'))
        print(f"[{n}/{len(files)}] {row['clip'][:40]:40s} live={live:4d} "
              f"show={row['show_rate']} simp50={row['sim_p50']} "
              f"agree={row['agree_rate']} | >=100px n={big:3d} "
              f"show={big_show / big:.3f}" if big else
              f"[{n}/{len(files)}] {row['clip'][:40]:40s} live={live:4d} "
              f"show={row['show_rate']} simp50={row['sim_p50']} "
              f"agree={row['agree_rate']} | >=100px n=0", flush=True)

    ok_rows = [r for r in rows if r['live']]
    if ok_rows:
        print('\n=== worst by show_rate ===')
        for r in sorted(ok_rows, key=lambda r: r['show_rate'])[:10]:
            print(f"  {r['show_rate']:.3f}  simp50={r['sim_p50']}  agree={r['agree_rate']}  "
                  f"{r['clip']}")
        sr = [r['show_rate'] for r in ok_rows]
        ar = [r['agree_rate'] for r in ok_rows if r['agree_rate'] is not None]
        print(f"\nclips={len(ok_rows)}  live_dets={sum(r['live'] for r in ok_rows)}")
        print(f"show_rate  min={min(sr):.3f} median={statistics.median(sr):.3f} max={max(sr):.3f}")
        if ar:
            print(f"agree_rate min={min(ar):.3f} median={statistics.median(ar):.3f} max={max(ar):.3f}")
        print('\n=== pooled by on-screen card height ===')
        for k in ('<60', '60-100', '100-160', '>160'):
            n = sum(r['buckets'][k]['n'] for r in ok_rows)
            if not n:
                print(f"  {k:8s} n=0")
                continue
            sh = sum(r['buckets'][k]['show_rate'] * r['buckets'][k]['n']
                     for r in ok_rows if r['buckets'][k]['n'])
            s50 = [r['buckets'][k]['sim_p50'] for r in ok_rows if r['buckets'][k]['sim_p50']]
            print(f"  {k:8s} n={n:5d}  show_rate={sh / n:.3f}  "
                  f"sim_p50(median over clips)={statistics.median(s50):.3f}" if s50 else
                  f"  {k:8s} n={n:5d}  show_rate={sh / n:.3f}")
    if a.out:
        with open(a.out, 'w') as fh:
            json.dump(rows, fh, indent=2)
        print(f'wrote {a.out}')


if __name__ == '__main__':
    main()
