#!/usr/bin/env python3
"""
Characterise WHICH cards the model confuses with the eval-set ground truth.

Two different questions, both answered here:

  actual confusers   For the real (blurry, angled) eval crops, which index cards
                     score HIGHER than the true card?  These are what actually
                     cause the wrong labels, so they are the set worth training
                     against.

  intrinsic look-alikes
                     Querying with the clean database scan of the true card,
                     which other cards are nearest?  These are look-alikes in the
                     embedding space regardless of capture conditions.

The two lists differ a lot: degradation (blur/glare/angle) pulls a crop toward
cards it does not actually resemble when clean, so training only against
intrinsic look-alikes would miss the real failure mode.

Usage:
  python analyze_confusions.py
  python analyze_confusions.py --sets eval_video --top 15
  python analyze_confusions.py --montage      # also write PNGs for visual review
"""

# Allow running from this subdirectory: resolve everything against the repo root.
import os as _os, sys as _sys
_REPO = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
_sys.path.insert(0, _REPO)
_os.chdir(_REPO)

import os
import json
import argparse
from collections import Counter, defaultdict

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--sets",    nargs="+", default=["eval_video"])
ap.add_argument("--index",   default="savedModels/dino_index.faiss")
ap.add_argument("--meta",    default="savedModels/dino_meta.json")
ap.add_argument("--card-db", default="cardDatabaseFull")
ap.add_argument("--top",     type=int, default=12)
ap.add_argument("--montage", action="store_true")
ap.add_argument("--out",     default="confusions")
args = ap.parse_args()


def load_vectors(index_path):
    """faiss must not be imported in a process that later runs torch on MPS."""
    cache = index_path + ".npy"
    if not (os.path.exists(cache)
            and os.path.getmtime(cache) >= os.path.getmtime(index_path)):
        import subprocess, sys
        subprocess.run(
            [sys.executable, "-c",
             "import sys, numpy as np, faiss;"
             "idx = faiss.read_index(sys.argv[1]);"
             "np.save(sys.argv[2], idx.reconstruct_n(0, idx.ntotal))",
             index_path, cache], check=True)
    return np.load(cache, mmap_mode="r")


VEC = load_vectors(args.index)
meta = json.load(open(args.meta))
names = [m["card_name"] for m in meta]
paths = [m["abs_path"] for m in meta]


def base_of(folder):
    p = folder.split("-")
    while p and p[-1].isdigit():
        p.pop()
    return "-".join(p).lower()


bases = np.array([base_of(n) for n in names])

import cv2
from PIL import Image
from yugioh_utils import DINOv2Extractor, imgPathToRGBTensor

extractor = DINOv2Extractor()

# ---------------------------------------------------------------------------
# Gather eval crops grouped by ground-truth card
# ---------------------------------------------------------------------------
groups = defaultdict(list)
for s in args.sets:
    mp = os.path.join(s, "manifest.json")
    if not os.path.exists(mp):
        continue
    for m in json.load(open(mp)):
        gt = base_of(m["label"] + "-0-0")
        groups[gt].append((m["label"], os.path.join(s, "crops", m["file"])))

report = {}

for gt, items in sorted(groups.items()):
    rows = np.where(bases == gt)[0]
    if len(rows) == 0:
        print(f"skip {gt}: not in index")
        continue

    # --- actual confusers over the real crops ---------------------------
    beat = Counter()          # card base -> how many crops it outranked truth on
    margin = defaultdict(list)  # card base -> (its sim - truth sim)
    truth_sims, truth_ranks = [], []

    for label, cpath in items:
        img = cv2.imread(cpath)
        if img is None:
            continue
        emb = extractor.extract_array(img)
        sims = VEC @ emb
        t_sim = float(sims[rows].max())
        truth_sims.append(t_sim)
        better = np.where(sims > t_sim)[0]
        truth_ranks.append(len(np.unique(bases[better])) + 1)
        seen = set()
        for i in better:
            b = bases[i]
            if b == gt or b in seen:
                continue
            seen.add(b)
            beat[b] += 1
            margin[b].append(float(sims[i]) - t_sim)

    # --- intrinsic look-alikes from the clean scan ----------------------
    clean_emb = extractor.extract(imgPathToRGBTensor(paths[rows[0]]))[0]
    csims = VEC @ clean_emb
    order = np.argsort(-csims)
    intrinsic, seen = [], set()
    for i in order:
        b = bases[i]
        if b == gt or b in seen:
            continue
        seen.add(b)
        intrinsic.append((b, float(csims[i])))
        if len(intrinsic) >= args.top:
            break

    report[gt] = {
        "label": items[0][0],
        "n_crops": len(items),
        "truth_sim_mean": float(np.mean(truth_sims)) if truth_sims else 0.0,
        "truth_rank_median": float(np.median(truth_ranks)) if truth_ranks else None,
        "actual": [
            {"card": b, "beat_on": beat[b], "of": len(items),
             "mean_margin": float(np.mean(margin[b]))}
            for b in [c for c, _ in beat.most_common(args.top)]
        ],
        "intrinsic": [{"card": b, "sim": s} for b, s in intrinsic],
    }

# ---------------------------------------------------------------------------
# Print
# ---------------------------------------------------------------------------
for gt, r in report.items():
    print(f"\n{'='*78}")
    print(f"{r['label']}   ({r['n_crops']} crops, "
          f"true-card sim {r['truth_sim_mean']:.3f}, "
          f"median rank {r['truth_rank_median']:.0f})")
    print(f"{'='*78}")
    print(f"  ACTUAL CONFUSERS (outrank the truth on real crops)")
    print(f"  {'card':<48} {'beats':>7} {'margin':>8}")
    for a in r["actual"]:
        print(f"  {a['card']:<48} {a['beat_on']:>3}/{a['of']:<3} {a['mean_margin']:>+8.3f}")
    if not r["actual"]:
        print("    (none — truth already ranks first on every crop)")
    print(f"\n  INTRINSIC LOOK-ALIKES (nearest to the clean scan)")
    print(f"  {'card':<48} {'sim':>8}")
    for a in r["intrinsic"][:8]:
        print(f"  {a['card']:<48} {a['sim']:>8.3f}")

os.makedirs(args.out, exist_ok=True)
json.dump(report, open(os.path.join(args.out, "confusions.json"), "w"), indent=2)
print(f"\nwrote {os.path.join(args.out, 'confusions.json')}")

# Union of everything worth training against
hard = sorted({a["card"] for r in report.values() for a in r["actual"]} |
              {a["card"] for r in report.values() for a in r["intrinsic"][:5]})
with open(os.path.join(args.out, "hard_negatives.txt"), "w") as f:
    f.write("\n".join(hard) + "\n")
print(f"wrote {len(hard)} hard negatives -> {os.path.join(args.out, 'hard_negatives.txt')}")

# ---------------------------------------------------------------------------
# Optional visual montages: truth scan | its crops | top confusers
# ---------------------------------------------------------------------------
if args.montage:
    def scan_for(b):
        i = np.where(bases == b)[0]
        return paths[i[0]] if len(i) else None

    CW, CH = 190, 275
    for gt, r in report.items():
        cols = []
        p = scan_for(gt)
        if p:
            cols.append(("TRUTH " + gt[:16], cv2.imread(p)))
        for label, cpath in groups[gt][:3]:
            cols.append(("crop", cv2.imread(cpath)))
        for a in r["actual"][:6]:
            sp = scan_for(a["card"])
            if sp is not None:
                cols.append((f"x{a['beat_on']} " + a["card"][:16], cv2.imread(sp)))
        canvas = np.full((CH + 26, len(cols) * CW, 3), 255, np.uint8)
        for i, (t, im) in enumerate(cols):
            if im is None:
                continue
            canvas[26:26 + CH - 6, i * CW + 3:i * CW + CW - 3] = \
                cv2.resize(im, (CW - 6, CH - 6))
            cv2.putText(canvas, t, (i * CW + 3, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 0, 0), 1)
        outp = os.path.join(args.out, f"{gt}.png")
        cv2.imwrite(outp, canvas)
        print(f"  montage -> {outp}")
