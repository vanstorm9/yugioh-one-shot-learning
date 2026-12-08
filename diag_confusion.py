#!/usr/bin/env python3
"""
Blur confusion diagnostic: which cards does retrieval mistake for which, and why.

For every crop in a (blurry) eval set it runs LoRA retrieval, and whenever the
top-1 card is wrong it records the confusion (ground-truth vs. the card that beat
it, with both similarities and the GT's rank). Confusions are grouped into
(ground-truth -> predicted) pairs, ranked by how often and how confidently the
wrong card wins, and rendered as side-by-side montages:

    [ blurry query crop ] | [ ground-truth gallery art ] | [ predicted gallery art ]

annotated with each card's cosine similarity, the GT rank, the crop's Laplacian
sharpness, and the confidence deficit (pred_sim - gt_sim). Use it to eyeball *why*
the model confuses a pair (shared colour/silhouette/frame) and to test remedies.

Outputs a ranked text table + PNG montages under --out.
"""
import os, sys, json, subprocess, argparse
from collections import defaultdict
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--set", default="eval_video_blur")
ap.add_argument("--index", default="savedModels/dino_index_lora.faiss")
ap.add_argument("--meta",  default="savedModels/dino_meta_lora.json")
ap.add_argument("--ckpt",  default="savedModels/dino_lora_holdout.pth",
                help="LoRA checkpoint; pass '' or 'none' to diagnose the frozen base.")
ap.add_argument("--out",   default="diag_confusion")
ap.add_argument("--pairs", type=int, default=12,
                help="How many top (gt->predicted) confusion pairs to render.")
ap.add_argument("--db-root", default="cardDatabaseFull",
                help="Fallback root for gallery art if meta abs_path is missing.")
args = ap.parse_args()
CKPT = None if args.ckpt.lower() in ("", "none") else args.ckpt


def load_vectors(index_path):
    cache = index_path + ".npy"
    if not (os.path.exists(cache)
            and os.path.getmtime(cache) >= os.path.getmtime(index_path)):
        print(f"exporting {index_path} -> {cache} (subprocess)...", flush=True)
        subprocess.run(
            [sys.executable, "-c",
             "import sys, numpy as np, faiss;"
             "idx = faiss.read_index(sys.argv[1]);"
             "np.save(sys.argv[2], idx.reconstruct_n(0, idx.ntotal))",
             index_path, cache], check=True)
    return np.load(cache, mmap_mode="r")


def base_name(folder):
    p = folder.split("-")
    while p and p[-1].isdigit():
        p.pop()
    return "-".join(p).lower()


VEC = load_vectors(args.index)
meta = json.load(open(args.meta))
assert len(meta) == VEC.shape[0]
row_base = [base_name(m["card_name"]) for m in meta]
row_path = [m.get("abs_path", "").lstrip("./") for m in meta]
vocab = sorted(set(row_base))
vidx = {b: i for i, b in enumerate(vocab)}
inv = np.array([vidx[b] for b in row_base])
present = set(vocab)

import cv2
from yugioh_utils import DINOv2Extractor
EXT = DINOv2Extractor(lora_checkpoint=CKPT)


def card_best(sims):
    """(best score per vocab card, best row index per vocab card)."""
    best = np.full(len(vocab), -np.inf, dtype=np.float32)
    np.maximum.at(best, inv, sims.astype(np.float32))
    return best


def best_row_for(card, sims):
    """Gallery row (meta index) that scored highest for a given base card."""
    rows = np.where(inv == vidx[card])[0]
    return int(rows[np.argmax(sims[rows])])


def rank_of(card, best):
    return int((best > best[vidx[card]]).sum())  # 0-based


crops_dir = os.path.join(args.set, "crops")
manifest = json.load(open(os.path.join(args.set, "manifest.json")))

# per-crop retrieval, collect confusions
confusions = defaultdict(list)      # (gt, pred) -> list of records
per_gt_miss = defaultdict(int)      # gt -> miss count
per_gt_total = defaultdict(int)
n_eval = 0
for m in manifest:
    gt = base_name(m["label"] + "-0-0")
    if gt not in present:
        continue
    img = cv2.imread(os.path.join(crops_dir, m["file"]))
    blur = cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    sims = VEC @ EXT.extract_array(img)
    best = card_best(sims)
    order = np.argsort(-best)
    pred = vocab[order[0]]
    n_eval += 1
    per_gt_total[gt] += 1
    if pred == gt:
        continue
    per_gt_miss[gt] += 1
    rec = {
        "file": m["file"], "blur": float(blur),
        "gt_sim": float(best[vidx[gt]]), "gt_rank": rank_of(gt, best),
        "pred_sim": float(best[vidx[pred]]),
        "gt_row": best_row_for(gt, sims), "pred_row": best_row_for(pred, sims),
    }
    rec["deficit"] = rec["pred_sim"] - rec["gt_sim"]
    confusions[(gt, pred)].append(rec)

# rank pairs: most frequent first, then largest mean deficit
pairs = sorted(confusions.items(),
               key=lambda kv: (len(kv[1]), np.mean([r["deficit"] for r in kv[1]])),
               reverse=True)

print(f"\n{args.set}: {n_eval} crops evaluated "
      f"({'LoRA' if CKPT else 'frozen base'} embedding)\n")
print("most-missed ground-truth cards (miss / total):")
for gt, miss in sorted(per_gt_miss.items(), key=lambda kv: -kv[1]):
    print(f"  {gt:<34} {miss}/{per_gt_total[gt]}")
print(f"\ntop confusion pairs  (gt -> predicted):")
print(f"  {'ground truth':<28} {'predicted':<28} {'n':>3} "
      f"{'gt_sim':>7} {'pr_sim':>7} {'defc':>6} {'gt_rk':>6}")
for (gt, pred), recs in pairs:
    n = len(recs)
    gs = np.mean([r["gt_sim"] for r in recs])
    ps = np.mean([r["pred_sim"] for r in recs])
    df = np.mean([r["deficit"] for r in recs])
    rk = np.mean([r["gt_rank"] for r in recs])
    print(f"  {gt:<28} {pred:<28} {n:>3} {gs:>7.3f} {ps:>7.3f} "
          f"{df:>+6.3f} {rk:>6.0f}")


# ---- montage rendering ----
def load_ref(row):
    p = row_path[row]
    if p and os.path.exists(p):
        return cv2.imread(p)
    return None


def panel(img, h=320):
    if img is None:
        img = np.full((h, h, 3), 60, np.uint8)
    scale = h / img.shape[0]
    return cv2.resize(img, (int(img.shape[1] * scale), h))


def labelled(img, lines, color=(255, 255, 255)):
    img = img.copy()
    bar = np.zeros((26 * (len(lines) + 1), img.shape[1], 3), np.uint8)
    for i, t in enumerate(lines):
        cv2.putText(bar, t, (6, 20 + i * 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, color, 1, cv2.LINE_AA)
    return np.vstack([img, bar])


os.makedirs(args.out, exist_ok=True)
for rank, ((gt, pred), recs) in enumerate(pairs[:args.pairs]):
    ex = max(recs, key=lambda r: r["deficit"])   # most confidently wrong exemplar
    q = panel(cv2.imread(os.path.join(crops_dir, ex["file"])))
    gt_ref = panel(load_ref(ex["gt_row"]))
    pr_ref = panel(load_ref(ex["pred_row"]))
    q = labelled(q, [f"QUERY blur={ex['blur']:.0f}", ex["file"]], (0, 255, 255))
    gt_ref = labelled(gt_ref, [f"GT {gt[:24]}",
                               f"sim={ex['gt_sim']:.3f} rank#{ex['gt_rank']}"],
                      (0, 255, 0))
    pr_ref = labelled(pr_ref, [f"PRED {pred[:22]}",
                               f"sim={ex['pred_sim']:.3f} defc {ex['deficit']:+.3f}"],
                      (0, 0, 255))
    h = max(q.shape[0], gt_ref.shape[0], pr_ref.shape[0])
    row = np.hstack([np.vstack([p, np.zeros((h - p.shape[0], p.shape[1], 3), np.uint8)])
                     for p in (q, gt_ref, pr_ref)])
    fn = os.path.join(args.out, f"{rank:02d}_{gt[:20]}__VS__{pred[:20]}_n{len(recs)}.png")
    cv2.imwrite(fn, row)

print(f"\nrendered {min(args.pairs, len(pairs))} montages -> {args.out}/")
