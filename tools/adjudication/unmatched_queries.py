"""Query sheets for the UNMATCHED_art groups: 6 random crops per group, 7 groups per sheet.

These groups are crops the recogniser was confidently wrong about - adjudication proved they are real
cards but not the predicted one (a pip row on a predicted Trap, a level count that cannot be the
predicted card's). The sheets are the query side of an exhaustive gallery sweep; the gallery side is
unmatched_shards.py. The sample is seeded so a re-run shows the judges the same crops.

Usage: python3 -I unmatched_queries.py <repo> <outdir> [seed]
"""
import json, os, random, sys

import cv2
import numpy as np

repo, outdir = sys.argv[1], sys.argv[2]
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 7
ROOT = os.environ.get("ADJ_ROOT") or os.path.expanduser("~/data/yt_tournament")
SRC = os.path.join(ROOT, "UNMATCHED_art")
os.makedirs(outdir, exist_ok=True)

TW, TH = 180, 250
NC = 6                     # crops sampled per group
PAD = 8
PER = 5                    # groups per sheet; 6 would push the canvas past 1568px and get it downscaled

groups = sorted(d for d in os.listdir(SRC) if os.path.isdir(os.path.join(SRC, d)))
rng = random.Random(seed)
index = []
for chunk in range(0, len(groups), PER):
    batch = groups[chunk:chunk + PER]
    W = PAD + NC * (TW + PAD)
    H = PAD + len(batch) * (TH + 40)
    cv = np.full((H, W, 3), 26, np.uint8)
    for gi, g in enumerate(batch):
        qid = f"Q{chunk + gi + 1:02d}"
        files = sorted(f for f in os.listdir(os.path.join(SRC, g)) if f.endswith(".jpg"))
        pick = files if len(files) <= NC else rng.sample(files, NC)
        y = PAD + gi * (TH + 40)
        cv2.putText(cv, f"[{qid}] currently filed as {g}  n={len(files)}", (PAD, y + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (90, 220, 255), 1, cv2.LINE_AA)
        yy = y + 22
        for i, f in enumerate(sorted(pick)):
            im = cv2.imread(os.path.join(SRC, g, f))
            x = PAD + i * (TW + PAD)
            if im is not None:
                cv[yy:yy + TH, x:x + TW] = cv2.resize(im, (TW, TH), interpolation=cv2.INTER_CUBIC)
        index.append({"qid": qid, "filed_as": g, "n": len(files), "sampled": sorted(pick)})
    cv2.imwrite(os.path.join(outdir, f"queries_{chunk // PER + 1}.png"), cv)

json.dump(index, open(os.path.join(outdir, "queries.json"), "w"), indent=1)
print(f"{len(index)} query groups -> {(len(groups) + PER - 1) // PER} sheets in {outdir}")
