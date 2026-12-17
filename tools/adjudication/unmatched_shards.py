"""Shard the whole card gallery into contact sheets so N judges can sweep every card exactly once.

One judge per shard, each judge sees every query, so the gallery is covered once rather than N times
- the opposite factoring (one judge per query) would make each judge read the whole 14k gallery.

Tiles are labelled with a shard-local id, not the card name: a name does not fit under a 112px tile
and a transcribed name invites a typo that silently renames a directory. Judges return ids, and
shard_<n>.json resolves them. Sheets stay under 1568px on both axes so they are not downscaled on
read, which is what keeps frame colour and the pip row legible at this tile size.

Usage: python3 -I unmatched_shards.py <repo> <outdir> [n_shards]
"""
import glob, json, os, sys

import cv2
import numpy as np

repo, outdir = sys.argv[1], sys.argv[2]
NSHARD = int(sys.argv[3]) if len(sys.argv) > 3 else 42
GALLERY = os.path.join(repo, "cardDatabaseFull")
os.makedirs(outdir, exist_ok=True)

TW, TH = 112, 163
LAB = 16
COLS, ROWS = 13, 8
PER = COLS * ROWS

cards = sorted(d for d in os.listdir(GALLERY) if os.path.isdir(os.path.join(GALLERY, d)))
print(f"{len(cards)} cards -> {NSHARD} shards")

# contiguous alphabetical shards: archetype siblings stay together, so a judge sees a coherent family
# and can rule a whole family in or out at once
bounds = [round(i * len(cards) / NSHARD) for i in range(NSHARD + 1)]
manifest = []
for s in range(NSHARD):
    chunk = cards[bounds[s]:bounds[s + 1]]
    mapping = {}
    nsheet = 0
    for c0 in range(0, len(chunk), PER):
        page = chunk[c0:c0 + PER]
        W = COLS * (TW + 6) + 6
        H = ROWS * (TH + LAB) + 6
        cv = np.full((H, W, 3), 26, np.uint8)
        for k, card in enumerate(page):
            r, c = divmod(k, COLS)
            tid = f"S{s + 1:02d}-{c0 + k + 1:03d}"
            mapping[tid] = card
            x = 6 + c * (TW + 6)
            y = 6 + r * (TH + LAB)
            fs = sorted(glob.glob(os.path.join(GALLERY, card, "*.jpg"))
                        + glob.glob(os.path.join(GALLERY, card, "*.png")))
            if fs:
                im = cv2.imread(fs[0])
                if im is not None:
                    cv[y:y + TH, x:x + TW] = cv2.resize(im, (TW, TH), interpolation=cv2.INTER_AREA)
            cv2.putText(cv, tid, (x, y + TH + 12), cv2.FONT_HERSHEY_SIMPLEX,
                        0.33, (200, 200, 200), 1, cv2.LINE_AA)
        nsheet += 1
        cv2.imwrite(os.path.join(outdir, f"shard{s + 1:02d}_p{nsheet}.png"), cv)
    json.dump(mapping, open(os.path.join(outdir, f"shard{s + 1:02d}.json"), "w"), indent=0)
    manifest.append({"shard": s + 1, "cards": len(chunk), "sheets": nsheet,
                     "first": chunk[0], "last": chunk[-1]})
    print(f"  shard {s + 1:02d}: {len(chunk)} cards, {nsheet} sheets, {chunk[0]} .. {chunk[-1]}")

json.dump(manifest, open(os.path.join(outdir, "shards.json"), "w"), indent=1)
