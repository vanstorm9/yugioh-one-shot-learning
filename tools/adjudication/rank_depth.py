"""Rank of the TRUE card in a full-gallery search, for renders at broadcast scale.

The growing-candidate-list plan needs a fallback for a crop whose card is not yet in the
list. A blind visual scan of all 14,697 arts costs ~191 image reads; a scan of the model's
top-K costs ceil(K/77) reads at legible tile size. This measures the K at which the true
card is present, so the fallback can be a short candidate sheet instead of the gallery.

Usage: python3 -I rank_depth.py <repo> <n_cards> [seed] [hmax]
  hmax: force renders under this pixel height (0 = natural ladder)
"""
import glob, json, os, random, sys
import numpy as np

repo = sys.argv[1]
n_cards = int(sys.argv[2])
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 11
hmax = int(sys.argv[4]) if len(sys.argv) > 4 else 0

sys.path.insert(0, repo)
os.chdir(repo)
import cv2
from recognize import CardRecognizer
from broadcast_aug import broadcast

dirs = sorted(d for d in os.listdir("cardDatabaseFull")
              if os.path.isdir(os.path.join("cardDatabaseFull", d)))
random.seed(seed)
pick = random.sample(dirs, min(n_cards, len(dirs)))

rec = CardRecognizer(yolo_path="savedModels/detector_obb_round2.pt",
                     index_path="savedModels/dino_index_b6.faiss",
                     meta_path="savedModels/dino_meta_b6.json",
                     lora_checkpoint="savedModels/dino_lora_broadcast_r4.pth",
                     whiten=True, use_title_ocr=False)

DEPTH = 1000
rows = []
for n, card in enumerate(pick):
    fs = sorted(glob.glob(f"cardDatabaseFull/{card}/*.jpg")
                + glob.glob(f"cardDatabaseFull/{card}/*.png"))
    if not fs:
        continue
    scan = cv2.imread(fs[0])
    if scan is None:
        continue
    crop = broadcast(scan)
    if hmax:
        # the AR branch never draws under ~100px, so retry until the broadcast ladder lands small
        for _ in range(60):
            if crop.shape[0] < hmax:
                break
            crop = broadcast(scan)
    v = np.asarray(rec._whiten(rec._tta_embed(crop))).reshape(1, -1)
    sc, ix = rec._search(v, DEPTH)
    sc, ix = np.asarray(sc).ravel(), np.asarray(ix).ravel()
    seen, rank = [], None
    for s, j in zip(sc, ix):
        nm = rec.meta[int(j)]["card_name"]
        if nm in seen:
            continue
        seen.append(nm)
        if nm == card:
            rank = len(seen)
            break
    rows.append({"card": card, "h": int(crop.shape[0]), "rank": rank,
                 "top1": seen[0] if seen else None, "sim": float(sc[0])})
    if (n + 1) % 100 == 0:
        print(f"  {n+1}/{len(pick)}", flush=True)

json.dump(rows, open(os.path.expanduser(
    "~/.claude/jobs/4a2748cc/tmp/rank_depth.json"), "w"))

small = [r for r in rows if r["h"] < 100]
for lbl, v in (("ALL RENDERS", rows), ("UNDER 100 px", small)):
    if not v:
        continue
    print(f"\n=== {lbl}  n={len(v)}  (median h {int(np.median([r['h'] for r in v]))})")
    print(f"{'candidate sheet':>18} {'reads':>6} {'true card present':>18}")
    for K in (1, 5, 10, 20, 50, 77, 154, 231, 500, DEPTH):
        hit = sum(1 for r in v if r["rank"] and r["rank"] <= K)
        print(f"{'top-' + str(K):>18} {-(-K // 77):6} {100 * hit / len(v):17.1f}%")
    miss = sum(1 for r in v if not r["rank"])
    print(f"  beyond {DEPTH}: {miss} ({100 * miss / len(v):.1f}%)")
