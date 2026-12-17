"""Round 2 of the unmatched sweep: one sheet per query, crops and finalists at full tile size.

Round 1 asks 42 judges to nominate from ~112px tiles, which is enough to shortlist on frame type and
pip count but not to decide. This renders each query's crops beside only its nominated cards, large
enough to count pips and read a silhouette, so the final call rests on the same evidence the
adjudication rejections did.

Usage: python3 -I unmatched_finalists.py <repo> <sweepdir> <nominations.json> <outdir>
"""
import glob, json, os, sys

import cv2
import numpy as np

repo, sweep, nomp, outdir = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
ROOT = os.environ.get("ADJ_ROOT") or os.path.expanduser("~/data/yt_tournament")
SRC = os.path.join(ROOT, "UNMATCHED_art")
GALLERY = os.path.join(repo, "cardDatabaseFull")
os.makedirs(outdir, exist_ok=True)

queries = {q["qid"]: q for q in json.load(open(os.path.join(sweep, "queries.json")))}
noms = json.load(open(nomp))
tilemap = {}
for f in glob.glob(os.path.join(sweep, "shard*.json")):
    if os.path.basename(f) == "shards.json":
        continue
    tilemap.update(json.load(open(f)))

# A close call between two candidates needs bigger tiles than a 10-way shortlist; override these and
# re-run with a trimmed nominations file to get a second look.
TW = int(os.environ.get("FIN_TW", 182))
TH = int(TW * 254 / 182)
PAD = 6
COLS = int(os.environ.get("FIN_COLS", 8))


def tile(cv, im, x, y, label, colour=(200, 200, 200)):
    if im is not None:
        cv[y:y + TH, x:x + TW] = cv2.resize(im, (TW, TH), interpolation=cv2.INTER_CUBIC)
    cv2.putText(cv, label[:26], (x, y + TH + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.33, colour, 1,
                cv2.LINE_AA)


index = {}
for qid, tiles in sorted(noms.items()):
    q = queries[qid]
    crops = q["sampled"]
    cards = [(t, tilemap[t]) for t in tiles if t in tilemap]
    rows = 1 + (len(cards) + COLS - 1) // COLS
    W = PAD + COLS * (TW + PAD)
    H = PAD + rows * (TH + 20) + 24 * rows
    cv = np.full((H, W, 3), 26, np.uint8)

    cv2.putText(cv, f"[{qid}] CROPS - filed as {q['filed_as']} (wrong)", (PAD, PAD + 13),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (90, 220, 255), 1, cv2.LINE_AA)
    y = PAD + 20
    for i, f in enumerate(crops[:COLS]):
        tile(cv, cv2.imread(os.path.join(SRC, q["filed_as"], f)), PAD + i * (TW + PAD), y, f"crop {i + 1}")

    y += TH + 38
    cv2.putText(cv, "CANDIDATES nominated by the shard sweep", (PAD, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (120, 255, 150), 1, cv2.LINE_AA)
    for i, (tid, card) in enumerate(cards):
        r, c = divmod(i, COLS)
        fs = sorted(glob.glob(os.path.join(GALLERY, card, "*.jpg"))
                    + glob.glob(os.path.join(GALLERY, card, "*.png")))
        im = cv2.imread(fs[0]) if fs else None
        tile(cv, im, PAD + c * (TW + PAD), y + r * (TH + 44), tid, (150, 200, 255))

    cv2.imwrite(os.path.join(outdir, f"final_{qid}.png"), cv)
    index[qid] = {"filed_as": q["filed_as"], "candidates": {t: c for t, c in cards}}
    print(f"{qid}: {len(crops)} crops vs {len(cards)} candidates -> final_{qid}.png  ({W}x{H})")

json.dump(index, open(os.path.join(outdir, "finalists.json"), "w"), indent=1)
