#!/usr/bin/env python3
"""Render held-out cards through broadcast_aug, classify them, and write annotated images.

Answers "what do the synthetic queries actually look like, and which ones does the model get
wrong" -- eval_heldout.py reports only the score. Every tile is labelled with its truth,
prediction, cosine and severity, so a miss can be read off the sheet instead of inferred.

Severity is swept because eval_heldout calls broadcast() with its defaults, which pins every
reported synthetic number to severity="harsh", defects=False -- so the 20% of training renders
drawn with --defect-p have never been scored.

  python viz_heldout_renders.py --ckpt savedModels/dino_lora_broadcast_r11b_ep3.pth --cards 120
"""
import argparse
import json
import os
import random

import cv2
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', default='./savedModels/dino_lora_broadcast_r11b_ep3.pth')
ap.add_argument('--gallery', default='./cardDatabaseFull')
ap.add_argument('--out', default=os.path.expanduser('~/data/yt_tournament/viz/r11b_ep3_renders'))
ap.add_argument('--cards', type=int, default=120, help='held-out cards to sample')
ap.add_argument('--distractors', type=int, default=14197)
ap.add_argument('--batch', type=int, default=32)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--tile', type=int, default=240, help='contact-sheet tile height')
ap.add_argument('--cols', type=int, default=6)
ap.add_argument('--only-names', default='',
                help="JSON list of card names; score only those of this ckpt's holdout")
a = ap.parse_args()

# (label, severity, defects) -- the last one is the path eval_heldout never measures.
VARIANTS = [('normal', 'normal', False),
            ('moderate', 'moderate', False),
            ('harsh', 'harsh', False),
            ('harsh+defects', 'harsh', True)]

GREEN, RED, WHITE, BLACK = (80, 200, 80), (60, 60, 230), (255, 255, 255), (0, 0, 0)


def key(folder):
    parts = folder.split('-')
    while parts and (parts[-1].isdigit() or parts[-1] == ''):
        parts.pop()
    return '-'.join(parts).lower()


def banner(img, lines, ok):
    """Caption strip under the render, so nothing covers the card itself."""
    w = max(img.shape[1], 300)
    pad = cv2.copyMakeBorder(img, 0, 22 * len(lines) + 8, 0, max(0, w - img.shape[1]),
                             cv2.BORDER_CONSTANT, value=BLACK)
    for i, t in enumerate(lines):
        cv2.putText(pad, t, (6, img.shape[0] + 18 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.46, GREEN if (ok and i == 0) else (RED if i == 0 else WHITE), 1,
                    cv2.LINE_AA)
    cv2.rectangle(pad, (0, 0), (pad.shape[1] - 1, pad.shape[0] - 1),
                  GREEN if ok else RED, 3)
    return pad


def sheet(tiles, cols, tile_h):
    if not tiles:
        return None
    norm = []
    for t in tiles:
        s = tile_h / t.shape[0]
        norm.append(cv2.resize(t, (max(1, int(t.shape[1] * s)), tile_h)))
    tw = max(t.shape[1] for t in norm)
    norm = [cv2.copyMakeBorder(t, 0, 0, 0, tw - t.shape[1], cv2.BORDER_CONSTANT, value=BLACK)
            for t in norm]
    rows = [np.hstack(norm[i:i + cols]) for i in range(0, len(norm), cols)]
    rw = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 0, 0, rw - r.shape[1], cv2.BORDER_CONSTANT, value=BLACK)
            for r in rows]
    return np.vstack(rows)


def main():
    import finetune_arcface as FT
    from broadcast_aug import broadcast
    from PIL import Image

    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    ck = torch.load(a.ckpt, map_location='cpu')
    held = sorted(ck.get('held_out_names') or [])
    if not held:
        raise SystemExit(f'{a.ckpt} records no held_out_names')
    if a.only_names:
        # Same contract as eval_heldout --only-names: intersect with this ckpt's own holdout,
        # so a card the checkpoint trained on is never scored as generalisation.
        want = set(json.load(open(a.only_names)))
        held = [c for c in held if c in want]
        if not held:
            raise SystemExit(f'none of the {len(want)} requested names are held out by {a.ckpt}')
        print(f'  restricted to {len(held)} of {len(want)} requested names')
    print(f'{os.path.basename(a.ckpt)} epoch={ck.get("epoch")} held_out={len(held)}')

    backbone, _ = FT.build_model(ck['num_classes'], dev)
    backbone.load_state_dict(ck['backbone'], strict=False)
    backbone.eval()

    classes = sorted(f for f in os.listdir(a.gallery)
                     if os.path.isdir(os.path.join(a.gallery, f)))
    heldset = set(held)
    rng = random.Random(a.seed)
    distract = rng.sample([c for c in classes if c not in heldset],
                          min(a.distractors, len(classes) - len(heldset)))
    sample = sorted(rng.sample(held, min(a.cards, len(held))))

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

    idx_paths = [(key(f), first(f)) for f in held + distract]
    idx_paths = [(k, p) for k, p in idx_paths if p]
    print(f'index: {len(idx_paths)} clean scans '
          f'({len(held)} held-out + {len(distract)} distractors)', flush=True)
    gal = embed([cv2.imread(p) for _, p in idx_paths])
    gal /= np.linalg.norm(gal, axis=1, keepdims=True) + 1e-9
    gkeys = np.array([k for k, _ in idx_paths])

    os.makedirs(a.out, exist_ok=True)
    summary, misses, recs = {}, [], []
    for label, sev, dfx in VARIANTS:
        random.seed(a.seed + 1)          # broadcast() draws from the global RNG
        crops, truth = [], []
        for f in sample:
            p = first(f)
            src = cv2.imread(p) if p else None
            if src is None:
                continue
            crops.append(broadcast(src, defects=dfx, severity=sev))
            truth.append(key(f))
        q = embed(crops)
        q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-9
        sims = q @ gal.T
        best = np.argmax(sims, axis=1)
        pred = gkeys[best]
        top = sims[np.arange(len(best)), best]

        d_ok = os.path.join(a.out, label, 'correct')
        d_no = os.path.join(a.out, label, 'wrong')
        os.makedirs(d_ok, exist_ok=True)
        os.makedirs(d_no, exist_ok=True)
        tiles, nok = [], 0
        for i, (c, t, p_, s) in enumerate(zip(crops, truth, pred, top)):
            ok = (t == p_)
            nok += ok
            lines = [f'{"OK " if ok else "WRONG"}  sim={s:.3f}',
                     f'truth: {t[:34]}']
            if not ok:
                lines.append(f'pred : {p_[:34]}')
            lines.append(f'{label}  h={c.shape[0]}px')
            tile = banner(c, lines, ok)
            tiles.append(tile)
            fn = f'{i:03d}_{"ok" if ok else "WRONG"}_{t[:40]}.png'
            cv2.imwrite(os.path.join(d_ok if ok else d_no, fn), tile)
            if not ok:
                misses.append(tile)
            recs.append({'variant': label, 'truth': t, 'pred': p_, 'sim': round(float(s), 4),
                         'height': int(c.shape[0]), 'correct': bool(ok)})
        acc = 100.0 * nok / max(1, len(crops))
        summary[label] = (nok, len(crops), acc)
        s_img = sheet(tiles, a.cols, a.tile)
        if s_img is not None:
            cv2.imwrite(os.path.join(a.out, f'sheet_{label}.png'), s_img)
        print(f'  {label:14s} {nok:4d}/{len(crops):<4d} = {acc:6.2f}%', flush=True)

    if misses:
        m = sheet(misses, a.cols, a.tile)
        cv2.imwrite(os.path.join(a.out, 'sheet_ALL_MISSES.png'), m)
        print(f'  wrote sheet_ALL_MISSES.png ({len(misses)} misses)')
    else:
        print('  no misses to sheet')

    with open(os.path.join(a.out, 'results.json'), 'w') as fh:
        json.dump({'ckpt': a.ckpt, 'cards': len(sample),
                   'gallery': len(idx_paths), 'summary': summary, 'records': recs}, fh, indent=2)
    print(f'\nwrote {a.out}')


if __name__ == '__main__':
    main()
