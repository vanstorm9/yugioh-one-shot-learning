#!/usr/bin/env python3
"""Assemble a training list where final-footage/clean crops are a chosen share of the dataset.

The share has to be computed against what the trainer actually iterates, not against the
jsonl alone: CardDataset adds one gallery scan per surviving class and replicates it
SCAN_VARIANTS times, so those renders are the bulk of the dataset and never appear in any
jsonl. Counting only the jsonl rows would put clean footage at a few percent while appearing
to be a third.

Clean crops are oversampled rather than the other sources downsampled, so no labelled data
is discarded. Each replica is a fresh REAL_TRANSFORM draw of the same crop, so the views
differ slightly; this is domain balancing, not new information, and the replication factor
is printed so the distinction stays visible.

  python compose_dataset.py --out train_r11.jsonl \\
      --clean ~/data/yt_tournament/footage_splits/train/labels.jsonl \\
      --other ~/data/yt_tournament/final_dataset_r9_combined/train_r9.jsonl \\
      --clean-fraction 0.35 --scan-variants 6 --holdout-n 500
"""
import argparse
import collections
import json
import math
import os

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('--clean', required=True, help='labels.jsonl from label_footage_splits.py')
ap.add_argument('--other', action='append', default=[], help='other dataset lists; repeatable')
ap.add_argument('--gallery', default='./cardDatabaseFull')
ap.add_argument('--clean-fraction', type=float, default=0.35)
ap.add_argument('--scan-variants', type=int, default=6)
ap.add_argument('--holdout-n', type=int, default=500)
ap.add_argument('--max-replicas', type=int, default=12,
                help='cap oversampling; the achieved share is reported when it binds')
a = ap.parse_args()


def rows_of(path):
    """(absolute crop path, card) per row, resolved against the list's own directory."""
    base = os.path.dirname(os.path.abspath(path))
    out = []
    for line in open(path):
        r = json.loads(line)
        p = r['file'] if os.path.isabs(r['file']) else os.path.join(base, r['file'])
        out.append((p, r['card'], r.get('source', os.path.basename(base))))
    return out


def main():
    clean = rows_of(a.clean)
    other = [e for p in a.other for e in rows_of(p)]
    if not clean:
        raise SystemExit(f'{a.clean} has no rows -- nothing to balance')

    n_classes = len([d for d in os.listdir(a.gallery)
                     if os.path.isdir(os.path.join(a.gallery, d))]) - a.holdout_n
    scans = n_classes * a.scan_variants

    # clean / (scans + other + clean) = f  ->  clean = f * (scans + other) / (1 - f)
    f = a.clean_fraction
    want = int(round(f * (scans + len(other)) / (1 - f)))
    reps = max(1, min(a.max_replicas, int(math.ceil(want / len(clean)))))

    emitted = []
    for i in range(reps):
        for p, card, src in clean:
            emitted.append({'file': p, 'card': card, 'source': 'clean-footage'})
            if len(emitted) >= want and i > 0:
                break
        if len(emitted) >= want and i > 0:
            break

    total = scans + len(other) + len(emitted)
    with open(a.out, 'w') as fh:
        for p, card, src in other:
            fh.write(json.dumps({'file': p, 'card': card, 'source': src}) + '\n')
        for m in emitted:
            fh.write(json.dumps(m) + '\n')

    print(f'gallery classes after holdout : {n_classes}')
    print(f'scan renders (classes x {a.scan_variants})   : {scans}')
    print(f'other labelled crops          : {len(other)}')
    print(f'clean crops, unique           : {len(clean)}')
    print(f'clean crops, after x{reps} oversample: {len(emitted)}')
    print(f'total dataset                 : {total}')
    print(f'clean share                   : {len(emitted) / total:.3f} (target {f:.2f})')
    if reps >= a.max_replicas and len(emitted) < want:
        print(f'NOTE: capped at {a.max_replicas} replicas, so the target share was not reached; '
              f'raise --max-replicas or accept the share above.')
    srcs = collections.Counter(m['source'] for m in emitted)
    print(f'wrote {a.out} ({len(other) + len(emitted)} rows; scans are added by the trainer)')
    print(f'  clean rows by source tag: {dict(srcs)}')


if __name__ == '__main__':
    main()
