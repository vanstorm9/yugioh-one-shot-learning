#!/usr/bin/env python3
"""Turn mined footage-split crops into a trainable dataset filed under <split>/<card>/<file>.

Stage two of build_footage_splits.py. Mined crops are written flat with source-video names
because nothing has determined their card yet; once a card is assigned they are hardlinked
into a directory named for it, which is the layout the adjudication rig's rebuild_all.py
produces and the layout finetune_arcface already resolves. After this step the directory
name IS the label and the jsonl only mirrors it.

Nothing here is ground truth. The card comes from the recogniser's own top-1, so it is a
pseudo-label: good enough to train on when the confidence filter is tight, circular if used
to score the model that produced it. --emit-sheets writes a manifest for the 4-up
adjudication rig, which is what turns the val/test splits into something a precision or
recall number can honestly be computed against.

  # 1. add the `id` field predict_mined_frames.py keys on
  python label_footage_splits.py --split train --prepare
  # 2. batched embed + FAISS over the split
  python tools/adjudication/predict_mined_frames.py . \\
      ~/data/yt_tournament/footage_splits/train/crops \\
      ~/data/yt_tournament/footage_splits/train/pred.jsonl
  # 3. file the confident ones by card
  python label_footage_splits.py --split train --file-by-card --min-sim 0.40
"""
import argparse
import collections
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument('--root', default=os.path.expanduser('~/data/yt_tournament/footage_splits'))
ap.add_argument('--split', required=True, choices=('train', 'val', 'test'))
ap.add_argument('--prepare', action='store_true', help='write crops/crops.jsonl with `id`')
ap.add_argument('--file-by-card', action='store_true', help='hardlink accepted crops by card')
ap.add_argument('--emit-sheets', action='store_true', help='write an adjudication manifest')
ap.add_argument('--min-sim', type=float, default=0.25,
                help='floor for a crop whose card is already anchored in its own video')
ap.add_argument('--anchor-sim', type=float, default=0.45,
                help='a sighting this confident anchors (source, card) on its own')
ap.add_argument('--min-anchors', type=int, default=2,
                help='anchor sightings needed before the floor applies to that card')
ap.add_argument('--min-gap-ratio', type=float, default=0.0)
ap.add_argument('--require-gate', action='store_true',
                help="accept only rows the shipped gate passes, not just --min-sim")
ap.add_argument('--min-h', type=int, default=0, help='drop crops shorter than this')
a = ap.parse_args()

BASE = os.path.join(a.root, a.split)
CROPS = os.path.join(BASE, 'crops')


def prepare():
    src = os.path.join(BASE, 'crops.jsonl')
    if not os.path.exists(src):
        raise SystemExit(f'{src} missing -- run build_footage_splits.py --mine first')
    dst = os.path.join(CROPS, 'crops.jsonl')
    n = 0
    with open(dst, 'w') as fh:
        for line in open(src):
            r = json.loads(line)
            r['id'] = r.get('id') or r['source']     # the predictor keys on `id`
            fh.write(json.dumps(r) + '\n')
            n += 1
    print(f'{a.split}: wrote {dst} ({n} rows)')


def accepted(r, anchors):
    """Admit a crop, trading the similarity floor for evidence that the card is really there.

    Raising recall by lowering the threshold alone also admits attractors -- mining produced
    316 crops predicted Diana-the-Light-Spirit, 97 Kageningen, 92 Wetlands, all at low
    similarity. So the floor only applies to a card already anchored in the *same* source
    video by --min-anchors confident sightings. A real card sits on the field across many
    sampled frames and earns anchors; an attractor is weak in every frame and earns none, so
    its low-similarity crops stay out. One video's evidence never licenses another's.
    """
    if a.min_h and r.get('h', 0) < a.min_h:
        return False
    if a.require_gate and not r.get('gate'):
        return False
    if r.get('gap_ratio', 0.0) < a.min_gap_ratio:
        return False
    sim = r.get('sim', 0.0)
    if sim >= a.anchor_sim:                    # its own evidence
        return True
    return sim >= a.min_sim and anchors.get((r['_src'], r['pred']), 0) >= a.min_anchors


def file_by_card():
    pred = os.path.join(BASE, 'pred.jsonl')
    if not os.path.exists(pred):
        raise SystemExit(f'{pred} missing -- run predict_mined_frames.py first')
    by_source = {json.loads(l)['file']: json.loads(l)['source']
                 for l in open(os.path.join(BASE, 'crops.jsonl'))}

    # Pass 1: which (source, card) pairs are anchored by confident sightings.
    anchors = collections.Counter()
    preds = []
    for line in open(pred):
        r = json.loads(line)
        r['_src'] = by_source.get(r['file'], r.get('id', '?'))
        preds.append(r)
        if r.get('sim', 0.0) >= a.anchor_sim:
            anchors[(r['_src'], r['pred'])] += 1
    anchored = {k for k, v in anchors.items() if v >= a.min_anchors}
    print(f'{a.split}: {len(anchored)} (source, card) pairs anchored at sim>={a.anchor_sim} '
          f'x{a.min_anchors}')

    rows, kept, by_floor = [], 0, 0
    per_src_total = collections.Counter()
    per_src_kept = collections.Counter()
    for r in preds:
        src = r['_src']
        per_src_total[src] += 1
        if not accepted(r, anchors):
            continue
        if r.get('sim', 0.0) < a.anchor_sim:
            by_floor += 1
        card = r['pred']
        dd = os.path.join(BASE, card)
        os.makedirs(dd, exist_ok=True)
        dst = os.path.join(dd, r['file'])
        if not os.path.exists(dst):
            try:
                os.link(os.path.join(CROPS, r['file']), dst)
            except FileNotFoundError:
                continue
        # "<card>/<fn>" resolves under this split for both finetune_arcface's first join and
        # combine_datasets.py, which joins against the jsonl's own directory.
        rows.append({'file': os.path.join(card, r['file']), 'card': card, 'sim': r['sim'],
                     'gap_ratio': r.get('gap_ratio'), 'source': src, 'h': r.get('h')})
        per_src_kept[src] += 1
        kept += 1

    out = os.path.join(BASE, 'labels.jsonl')
    with open(out, 'w') as fh:
        for m in rows:
            fh.write(json.dumps(m) + '\n')

    cards = len({m['card'] for m in rows})
    tot = sum(per_src_total.values())
    print(f'{a.split}: {kept}/{tot} crops accepted ({100 * kept / max(1, tot):.1f}%), '
          f'{cards} distinct cards -> {out}')
    print(f'  {kept - by_floor} by confidence alone, {by_floor} rescued by an anchored card '
          f'(sim {a.min_sim}-{a.anchor_sim})')
    print(f'{"source":44s} {"mined":>7s} {"kept":>7s} {"rate":>6s}')
    dropped = []
    for src in sorted(per_src_total):
        t, k = per_src_total[src], per_src_kept[src]
        print(f'{src[:44]:44s} {t:7d} {k:7d} {k / max(1, t):6.2f}')
        if k == 0:
            dropped.append(src)
    if dropped:
        # The gating condition for r11 is that every source is represented, and a confidence
        # filter favours easy footage, so a source can vanish here even though it was mined.
        print(f'\nWARNING: {len(dropped)} source(s) contribute no crop at this threshold: '
              f'{", ".join(dropped)}')
        print('r11 cannot claim coverage of every video until these are rescued '
              '(lower --min-sim, or adjudicate them by hand).')


def emit_sheets():
    pred = os.path.join(BASE, 'pred.jsonl')
    out = os.path.join(BASE, 'manifest.jsonl')
    n = 0
    with open(out, 'w') as fh:
        for line in open(pred):
            r = json.loads(line)
            fh.write(json.dumps({'file': r['file'], 'sim': r['sim'],
                                 'top5': r['top5']}) + '\n')
            n += 1
    print(f'{a.split}: wrote {out} ({n} rows) for tools/adjudication/sheets4.py')


if __name__ == '__main__':
    if not (a.prepare or a.file_by_card or a.emit_sheets):
        raise SystemExit('pick --prepare, --file-by-card or --emit-sheets')
    if a.prepare:
        prepare()
    if a.file_by_card:
        file_by_card()
    if a.emit_sheets:
        emit_sheets()
