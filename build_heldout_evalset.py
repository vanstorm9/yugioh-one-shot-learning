#!/usr/bin/env python3
"""Mine candidate crops for a real-footage eval set from videos that never entered training.

Why this exists: every labelled crop in train_r9.jsonl is unusable as a test set. The adjudicated
crops were grouped BY the recogniser's own top-1 and then confirmed by a human, so scoring that
model against them is circular; and r8/r9/r10 trained on them outright. Measuring real-footage
accuracy therefore needs fresh crops from footage no round has seen.

Held-out videos were established by parsing the training manifest's filenames (12 of the 19
tournament-clip videos appear in no training crop; the Houston clips do NOT qualify -- their
training crops are named ycsHoustonD*, and 61,319 of them are in train_r9).

This only mines and predicts. Labels come from adjudicating the output with the 4-up sheet rig
plus a negative control, the same procedure that put the Houston labels at 0.00-0.01% mislabels.

  python build_heldout_evalset.py --clips-per-video 4 --out ~/data/yt_tournament/heldout_eval
"""
import argparse
import collections
import glob
import json
import os
import sys

import cv2

CLEAN = ("/Users/anthonyl/Documents/Programming/github/p-projects/"
         "yugioh-one-shot-learning/final-footage/clean")
HELD_OUT = [
    '5JE-tNKY28Y', '7MNF5kyqs7A', 'AhbFqboGNUY', 'ISnAn4o2U3M', 'ax8AUgBOhQw', 'pDaQIM7TeUM',
    'Endymion-Witchcrafter-VS-Zenet-Pumpking',
    'Gladiator-Beast-VS-Harpie---YuGiOH--Remo',
    'LIVE-REMOTE-DUEL-Thunder-Dragon-Chaos-v',
    'Witchcrafter-Magistus-VS-Ashtra-Angelech',
    'YCS-BOLOGNA-Primite-Blue-Eyes-VS-Toon-Ro',
    'YCS-SHANGHAI---Harpie-Amazoness-VS-Brand',
]

ap = argparse.ArgumentParser()
ap.add_argument('--out', default=os.path.expanduser('~/data/yt_tournament/heldout_eval'))
ap.add_argument('--clips-per-video', type=int, default=4)
ap.add_argument('--frames-per-clip', type=int, default=10)
ap.add_argument('--stride-s', type=float, default=5.0)
ap.add_argument('--min-h', type=int, default=100,
                help='Skip detections shorter than this. Real labelled training crops sit at '
                     'p25 127 / p50 134 px; below ~100 px the art is not resolvable and '
                     'abstaining is the correct behaviour, so such crops cannot test accuracy.')
ap.add_argument('--index', default='./savedModels/dino_index_b6.faiss')
ap.add_argument('--meta',  default='./savedModels/dino_meta_b6.json')
ap.add_argument('--ckpt',  default='./savedModels/dino_lora_broadcast_r4.pth')
ap.add_argument('--yolo',  default='./savedModels/detector_obb_round8.pt')
ap.add_argument('--limit-videos', type=int, default=0)
a = ap.parse_args()


def main():
    import numpy as np
    from recognize import CardRecognizer, _rectify
    os.makedirs(a.out, exist_ok=True)
    # 'mined/' and the [card, score] pair form are what tools/adjudication/sheets4.py reads
    # (it resolves crops under $ADJ_ROOT/mined and indexes r["top5"][0][0]).
    cdir = os.path.join(a.out, 'mined')
    os.makedirs(cdir, exist_ok=True)

    vids = HELD_OUT[:a.limit_videos] if a.limit_videos else HELD_OUT
    rec = CardRecognizer(yolo_path=a.yolo, index_path=a.index, meta_path=a.meta,
                         lora_checkpoint=a.ckpt, whiten=True, top_k=5)

    man, kept, skipped = [], 0, collections.Counter()
    for vi, vid in enumerate(vids, 1):
        clips = sorted(glob.glob(os.path.join(CLEAN, 'tournament_clips', f'{vid}_c*.mp4')))
        clips = clips[:a.clips_per_video]
        if not clips:
            print(f'[{vi}/{len(vids)}] {vid}: NO CLIPS FOUND', flush=True)
            continue
        for path in clips:
            cap = cv2.VideoCapture(path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            step = max(1, int(round(fps * a.stride_s)))
            n = 0
            while n < a.frames_per_clip:
                cap.set(cv2.CAP_PROP_POS_FRAMES, n * step)
                ok, frame = cap.read()
                if not ok:
                    break
                for di, d in enumerate(rec.recognize(frame)):
                    if d.get('face_down'):
                        skipped['face_down'] += 1
                        continue
                    x1, y1, x2, y2 = d['box']
                    if (y2 - y1) < a.min_h:
                        skipped['too_small'] += 1
                        continue
                    if not d.get('predictions'):
                        skipped['no_pred'] += 1
                        continue
                    quad = d.get('quad')
                    crop = (_rectify(frame, np.array(quad, dtype=np.float32))
                            if quad else frame[max(0, y1):y2, max(0, x1):x2])
                    if crop is None or crop.size == 0:
                        skipped['empty'] += 1
                        continue
                    fn = f'{vid}_{os.path.basename(path)[:-4].split("_c")[-1]}_f{n:02d}_{di:02d}.png'
                    cv2.imwrite(os.path.join(cdir, fn), crop)
                    man.append({
                        'file': fn, 'video': vid,
                        'clip': os.path.basename(path), 'frame_idx': n * step,
                        'box_h': int(y2 - y1), 'sim': round(d['sim'], 4),
                        'margin': round(d.get('margin', 0.0), 4),
                        'gate': d.get('gate'), 'show': bool(d.get('show')),
                        'top5': [[p['card_name'], round(p['score'], 4)]
                                 for p in d['predictions'][:5]],
                    })
                    kept += 1
                n += 1
            cap.release()
            print(f'[{vi}/{len(vids)}] {os.path.basename(path)[:46]:46s} kept={kept}', flush=True)

    with open(os.path.join(a.out, 'manifest.jsonl'), 'w') as fh:
        for m in man:
            fh.write(json.dumps(m) + '\n')
    byvid = collections.Counter(m['video'] for m in man)
    print(f'\nkept {kept} crops from {len(byvid)} videos -> {a.out}/manifest.jsonl')
    for k, v in byvid.most_common():
        print(f'  {v:5d}  {k}')
    print('skipped:', dict(skipped))
    print(f"show=True on {sum(1 for m in man if m['show'])}/{kept} "
          f"({100 * sum(1 for m in man if m['show']) / max(1, kept):.1f}%)")


if __name__ == '__main__':
    sys.exit(main())
