#!/usr/bin/env python3
"""
What is the embedding actually keying on when two dissimilar cards score high?

Motivating case: Dark Magician (purple robes, gold frame) and Esper Girl (green
foliage, blonde girl) score 0.8682 in the frozen embedding, which is p99+0.039
over the database — genuinely elevated, not noise. They share no colour palette
and no subject.

The hypothesis is that the whole card is mostly FRAME, not art. A Yu-Gi-Oh card
fed at 224x224 devotes roughly two thirds of its pixels to border, title bar,
level stars, type line, text box and ATK/DEF block, all of which are identical
between any two Effect monsters. If that is what dominates, the embedding is
partly a card-TYPE detector rather than a card-IDENTITY one.

Tested by ablation: black out one region at a time and see which removal changes
the ranking.

  full        the card as the pipeline sees it
  frame only  art region blacked out
  art only    everything except the art region blacked out
  art crop    the art region alone, rescaled to fill the frame

If "frame only" reproduces the full ranking, frame similarity is doing the work.

Usage:
  python why_similar.py --card Dark-Magician
  python why_similar.py --card Dark-Magician --pairs 400   # database-wide stats
"""

import os
import sys
import json
import argparse
import subprocess

import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
os.chdir(REPO)

ap = argparse.ArgumentParser()
ap.add_argument("--card", default="Dark-Magician")
ap.add_argument("--neighbours", type=int, default=4)
ap.add_argument("--pairs", type=int, default=0,
                help="Also run database-wide statistics over N random cards")
ap.add_argument("--index", default="savedModels/dino_index.faiss")
ap.add_argument("--meta",  default="savedModels/dino_meta.json")
args = ap.parse_args()

OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

# Art window, as fractions of the card
ART = (0.19, 0.68, 0.09, 0.91)


def card_key(folder):
    p = folder.split("-")
    while p and p[-1].isdigit():
        p.pop()
    return "-".join(p).lower()


def load_index(index_path, meta_path):
    cache = index_path + ".npy"
    if not (os.path.exists(cache)
            and os.path.getmtime(cache) >= os.path.getmtime(index_path)):
        subprocess.run(
            [sys.executable, "-c",
             "import sys, numpy as np, faiss;"
             "i = faiss.read_index(sys.argv[1]);"
             "np.save(sys.argv[2], i.reconstruct_n(0, i.ntotal))",
             index_path, cache], check=True)
    vec = np.load(cache, mmap_mode="r")
    meta = json.load(open(meta_path))
    seen, rows = set(), []
    for i, m in enumerate(meta):
        if m["abs_path"] in seen:
            continue
        seen.add(m["abs_path"])
        rows.append(i)
    keys = np.array([card_key(meta[i]["card_name"]) for i in rows])
    _, first = np.unique(keys, return_index=True)
    first = np.sort(first)
    sel = [rows[i] for i in first]
    return (np.asarray(vec[sel], np.float32), keys[first],
            [meta[i]["abs_path"] for i in sel], [meta[i]["card_name"] for i in sel])


print("loading index...", flush=True)
VEC, KEYS, PATHS, NAMES = load_index(args.index, args.meta)
print(f"  {len(KEYS)} cards")

from yugioh_utils import DINOv2Extractor
ex = DINOv2Extractor(lora_checkpoint=None)      # frozen: interpretable spread


def variants(path):
    card = cv2.resize(cv2.imread(path), (500, 730))
    h, w = card.shape[:2]
    y0, y1 = int(ART[0] * h), int(ART[1] * h)
    x0, x1 = int(ART[2] * w), int(ART[3] * w)

    frame_only = card.copy()
    frame_only[y0:y1, x0:x1] = 0                # art removed

    art_only = np.zeros_like(card)
    art_only[y0:y1, x0:x1] = card[y0:y1, x0:x1]  # only art, in place

    art_crop = card[y0:y1, x0:x1]
    return {"full": card, "frame only": frame_only,
            "art only": art_only, "art crop": art_crop}


def embed_all(path):
    return {k: ex.extract_array(v) for k, v in variants(path).items()}


# ---------------------------------------------------------------------------
# The specific group
# ---------------------------------------------------------------------------
q = args.card.lower().replace(" ", "-").strip("-")
exact = [i for i, k in enumerate(KEYS) if k == q]
hits = exact or [i for i, k in enumerate(KEYS) if k.startswith(q)] \
    or [i for i, k in enumerate(KEYS) if q in k]
if not hits:
    print(f"no card matching {args.card!r}")
    sys.exit(1)
i = hits[0]
sims = VEC @ VEC[i]
sims[i] = -1
nb = np.argsort(-sims)[:args.neighbours]
med, p99 = float(np.median(sims[sims > -1])), float(np.percentile(sims[sims > -1], 99))

print(f"\ncentre: {NAMES[i]}")
print(f"database similarity: median {med:.4f}, p99 {p99:.4f}\n")

E = {int(j): embed_all(PATHS[int(j)]) for j in list(nb) + [i]}
VIEWS = ["full", "frame only", "art only", "art crop"]

print(f"{'neighbour':<40} " + "".join(f"{v:>12}" for v in VIEWS))
print("-" * (40 + 12 * len(VIEWS)))
rows = []
for j in nb:
    j = int(j)
    r = {v: float(E[i][v] @ E[j][v]) for v in VIEWS}
    r["name"] = NAMES[j]
    rows.append(r)
    print(f"{NAMES[j][:40]:<40} " + "".join(f"{r[v]:>12.4f}" for v in VIEWS))

print("-" * (40 + 12 * len(VIEWS)))
print(f"{'MEAN over these neighbours':<40} "
      + "".join(f"{np.mean([r[v] for r in rows]):>12.4f}" for v in VIEWS))

# Does the frame alone reproduce the full-card ranking?
print("\nrank correlation with the full-card ordering (1.0 = identical ranking):")
full_order = np.argsort([-r["full"] for r in rows])
for v in VIEWS[1:]:
    o = np.argsort([-r[v] for r in rows])
    agree = float(np.mean(full_order == o))
    print(f"  {v:<12} same order for {100*agree:>5.1f}% of positions")

json.dump(rows, open(os.path.join(OUT, f"why_{KEYS[i]}.json"), "w"), indent=2)

# ---------------------------------------------------------------------------
# Database-wide: how much of any two cards' similarity is just the frame?
# ---------------------------------------------------------------------------
if args.pairs:
    print(f"\n=== database-wide over {args.pairs} random cards ===")
    rng = np.random.default_rng(0)
    picks = rng.choice(len(KEYS), size=args.pairs, replace=False)
    embs = []
    for c, p in enumerate(picks, 1):
        embs.append(embed_all(PATHS[int(p)]))
        if c % 50 == 0:
            print(f"  {c}/{len(picks)}", flush=True)
    print(f"\n{'view':<12} {'mean sim between RANDOM cards':>32}")
    print("-" * 46)
    for v in VIEWS:
        M = np.stack([e[v] for e in embs])
        S = M @ M.T
        iu = np.triu_indices(len(M), k=1)
        print(f"{v:<12} {float(S[iu].mean()):>32.4f}")
    print("\nA high floor between RANDOM cards means that view carries mostly")
    print("shared structure rather than identity, so little of its similarity")
    print("range is left to separate one card from another.")
