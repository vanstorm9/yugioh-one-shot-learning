#!/usr/bin/env python3
"""Score a checkpoint's held-out one-shot retrieval at a resolution that can see real change.

The in-training metric queries 300 cards once each, which at p~=0.96 is a binomial standard error
of 1.13pp -- a 95% interval of about +/-2.2pp. r10's first three epochs spanned 94.7-96.0%, four
validation cards, so "stagnating" and "improving" were indistinguishable. Querying every held-out
card with several independent renders shrinks the interval enough to tell them apart:

    500 cards x 5 renders = 2500 queries -> SE ~= 0.4pp

Reports a Wilson interval so the number carries its own uncertainty, and splits accuracy by render
difficulty, since a single aggregate hides which regime regressed.

  python eval_heldout.py --ckpt savedModels/dino_lora_broadcast_r10.pth --renders 5
"""
import argparse
import json
import os
import random

import cv2
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', default='./savedModels/dino_lora_broadcast_r10.pth')
ap.add_argument('--gallery', default='./cardDatabaseFull')
ap.add_argument('--renders', type=int, default=5, help='independent renders per held-out card')
ap.add_argument('--distractors', type=int, default=3000)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--batch', type=int, default=48)
ap.add_argument('--tag', default='')
ap.add_argument('--only-names', default='',
                help='JSON list of card names; score only those of this ckpt\'s holdout')
a = ap.parse_args()


def wilson(k, n, z=1.96):
    """95% interval for a proportion; the normal approximation misbehaves near 1."""
    if not n:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def key(folder):
    """Collapse print variants of one card. NOTE: this mirrors finetune_arcface.build_val_set,
    including its flaw -- stripping every trailing numeric segment turns Jinzo-7-0-32809211 into
    'jinzo', merging a different card with Jinzo. Kept identical so numbers stay comparable."""
    parts = folder.split('-')
    while parts and parts[-1].isdigit():
        parts.pop()
    return '-'.join(parts).lower()


def main():
    import finetune_arcface as FT
    from broadcast_aug import broadcast
    from PIL import Image

    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    ck = torch.load(a.ckpt, map_location='cpu')
    held = sorted(ck.get('held_out_names') or [])
    if not held:
        raise SystemExit(f'{a.ckpt} records no held_out_names; cannot evaluate generalisation')
    if a.only_names:
        # Comparing two checkpoints needs cards held out from BOTH, or the scores describe
        # different tasks: r6 holds out 2,939 cards and r11b 500, overlapping in only 116.
        # Intersecting here keeps the per-checkpoint holdout as the source of truth -- a name
        # absent from this ckpt's holdout is dropped, never silently scored as generalisation.
        want = set(json.load(open(a.only_names)))
        held = [c for c in held if c in want]
        missing = len(want) - len(held)
        if not held:
            raise SystemExit(f'none of the {len(want)} requested names are held out by {a.ckpt}')
        print(f'  restricted to {len(held)} of {len(want)} requested names'
              + (f' ({missing} not held out by this ckpt)' if missing else ''))
    print(f'{os.path.basename(a.ckpt)} epoch={ck.get("epoch")} '
          f'val_top1_at_train={ck.get("val_top1")} held_out={len(held)} {a.tag}')

    backbone, _ = FT.build_model(ck['num_classes'], dev)
    backbone.load_state_dict(ck['backbone'], strict=False)
    backbone.eval()

    classes = sorted(f for f in os.listdir(a.gallery)
                     if os.path.isdir(os.path.join(a.gallery, f)))   # skips .DS_Store
    heldset = set(held)
    trained = [c for c in classes if c not in heldset]
    rng = random.Random(a.seed)
    distract = rng.sample(trained, min(a.distractors, len(trained)))

    def first(folder):
        d = os.path.join(a.gallery, folder)
        for fn in sorted(os.listdir(d)):
            if fn.lower().endswith(('.jpg', '.jpeg', '.png')):
                return os.path.join(d, fn)

    @torch.no_grad()
    def embed(imgs):
        out = []
        for i in range(0, len(imgs), a.batch):
            xs = []
            for b in imgs[i:i + a.batch]:
                im = Image.fromarray(cv2.cvtColor(b, cv2.COLOR_BGR2RGB))
                if FT.DINO_USE_ART_CROP:
                    im = FT.imgArtCropper(im)
                xs.append(FT.CLEAN_TRANSFORM(im))
            out.append(FT.extract_cls(backbone, torch.stack(xs).to(dev)).cpu().numpy())
        return np.concatenate(out)

    idx_folders = held + distract
    idx_paths = [(key(f), first(f)) for f in idx_folders]
    idx_paths = [(k, p) for k, p in idx_paths if p]
    print(f'index: {len(idx_paths)} clean scans ({len(held)} held-out + {len(distract)} distractors)',
          flush=True)
    gal = embed([cv2.imread(p) for _, p in idx_paths])
    gal /= np.linalg.norm(gal, axis=1, keepdims=True) + 1e-9
    gkeys = np.array([k for k, _ in idx_paths])

    random.seed(a.seed + 1)              # broadcast() draws from the global RNG
    hits = total = 0
    by_h = {}
    for r in range(a.renders):
        qs, qk, qh = [], [], []
        for f in held:
            p = first(f)
            if not p:
                continue
            src = cv2.imread(p)
            if src is None:
                continue
            crop = broadcast(src)
            qs.append(crop)
            qk.append(key(f))
            qh.append(crop.shape[0])
        q = embed(qs)
        q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-9
        pred = gkeys[np.argmax(q @ gal.T, axis=1)]
        ok = pred == np.array(qk)
        hits += int(ok.sum())
        total += len(ok)
        for h, good in zip(qh, ok):
            b = '<100' if h < 100 else '100-160' if h < 160 else '>160'
            s = by_h.setdefault(b, [0, 0])
            s[0] += int(good)
            s[1] += 1
        lo, hi = wilson(hits, total)
        print(f'  render {r + 1}/{a.renders}: cumulative {100 * hits / total:.2f}% '
              f'[{lo:.2f}, {hi:.2f}]  n={total}', flush=True)

    lo, hi = wilson(hits, total)
    print(f'\ntop1 = {100 * hits / total:.2f}%  95% CI [{lo:.2f}, {hi:.2f}]  '
          f'({hits}/{total} queries)')
    for b in ('<100', '100-160', '>160'):
        if b in by_h:
            k, n = by_h[b]
            blo, bhi = wilson(k, n)
            print(f'  render height {b:8s} {100 * k / n:6.2f}% [{blo:.2f}, {bhi:.2f}]  n={n}')


if __name__ == '__main__':
    main()
