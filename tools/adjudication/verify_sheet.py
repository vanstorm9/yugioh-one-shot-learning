"""Render one audit sheet per group: its crops, both ways up, beside the art it was labelled with.

A confirmed verdict can be wrong in two ways this catches - the whole group is a different card, or
the group pools more than one card. Each sheet shows the labelled art first, then the group's own
rank-2..5 candidates as distractors, so a judge can say "not this one, that one" instead of only
"no". Crops appear as mined and rotated 180, because the rectifier does not normalise rotation and
an inverted crop is unreadable until it is turned over.

Sheets stay under 1568px on both axes so they are not downscaled on read.

Usage: python3 -I verify_sheet.py <groups.txt> <outdir>
  groups.txt: one group index per line (blank lines and '#' comments ignored)
"""
import json
import os
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np

ROOT = os.environ.get("ADJ_ROOT") or os.path.expanduser("~/data/yt_tournament")
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GAL = os.path.join(REPO, "cardDatabaseFull")
REVIEW = os.path.join(ROOT, "unlabelled_cards_review")

TW, TH, PAD, LAB = 226, 316, 7, 20
COLS = 6
NCROP = 2        # per orientation
NALT = 3         # distractor candidates


def load_groups():
    rows = [json.loads(l) for l in open(os.path.join(REVIEW, "manifest.jsonl"))]
    g = defaultdict(list)
    for r in rows:
        g[r["top5"][0][0]].append(r)
    order = [c for c, _ in sorted(g.items(), key=lambda kv: -len(kv[1]))]
    return g, order


def gallery_art(card):
    d = os.path.join(GAL, card)
    if not os.path.isdir(d):
        return None
    files = sorted(f for f in os.listdir(d) if f.lower().endswith((".jpg", ".png")))
    return cv2.imread(os.path.join(d, files[0])) if files else None


def tile(cv, k, name, im, colour=(20, 20, 20)):
    c, rr = k % COLS, k // COLS
    y0 = PAD + rr * (TH + PAD + LAB)
    cv2.putText(cv, name[:34], (PAD + c * (TW + PAD), y0 + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, colour, 1, cv2.LINE_AA)
    if im is None:
        return
    sc = min(TW / im.shape[1], TH / im.shape[0])
    im = cv2.resize(im, (max(1, int(im.shape[1] * sc)), max(1, int(im.shape[0] * sc))),
                    interpolation=cv2.INTER_LANCZOS4)
    y = y0 + LAB + (TH - im.shape[0]) // 2
    x = PAD + c * (TW + PAD) + (TW - im.shape[1]) // 2
    cv[y:y + im.shape[0], x:x + im.shape[1]] = im


def main():
    want = [l.split("#")[0].strip() for l in open(sys.argv[1])]
    want = [int(w) for w in want if w]
    outdir = sys.argv[2]
    os.makedirs(outdir, exist_ok=True)

    groups, order = load_groups()
    index = {}
    for gi in want:
        card = order[gi]
        crops = sorted(groups[card], key=lambda r: -r["sim"])
        # spread picks across the similarity range so a mixed group shows as mixed
        step = max(1, len(crops) // NCROP)
        picks = crops[::step][:NCROP]
        alts = [c for c, _ in Counter(
            cc for r in crops for cc, _ in r["top5"][1:]).most_common(NALT)]

        cells = [("LABELLED: " + card, gallery_art(card))]
        for r in picks:
            im = cv2.imread(os.path.join(ROOT, "mined", r["file"]))
            cells.append((f"crop sim={r['sim']:.3f} as-mined", im))
        for r in picks:
            im = cv2.imread(os.path.join(ROOT, "mined", r["file"]))
            cells.append((f"crop sim={r['sim']:.3f} ROT180",
                          cv2.rotate(im, cv2.ROTATE_180) if im is not None else None))
        for a in alts:
            cells.append(("alt: " + a, gallery_art(a)))

        rowsn = (len(cells) + COLS - 1) // COLS
        cv = np.full((rowsn * (TH + PAD + LAB) + PAD, COLS * (TW + PAD) + PAD, 3), 248, np.uint8)
        for k, (nm, im) in enumerate(cells):
            tile(cv, k, nm, im, (150, 20, 20) if k == 0 else (20, 20, 20))
        out = os.path.join(outdir, f"verify_g{gi:04d}.png")
        cv2.imwrite(out, cv)
        index[f"g{gi:04d}"] = {"group": gi, "card": card, "n": len(crops),
                               "best_sim": max(r["sim"] for r in crops),
                               "alts": alts, "sheet": os.path.basename(out)}
        print(f"{out}  {cv.shape[1]}x{cv.shape[0]}  {card[:40]} (n={len(crops)})")

    json.dump(index, open(os.path.join(outdir, "verify_index.json"), "w"), indent=1)
    print(f"\n{len(index)} sheets -> {outdir}")


if __name__ == "__main__":
    main()
