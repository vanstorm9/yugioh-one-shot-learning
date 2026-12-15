#!/usr/bin/env python3
"""
Score the classifier across every labelled eval set and print one summary table.

This is the measurement step of the tuning loop: change the crop / pooling /
augmentation / index, rerun this, compare.  Results are appended to
eval_history.jsonl so successive iterations can be diffed.

Usage:
  python eval_all_sets.py --tag "no-crop + cls+patch"
  python eval_all_sets.py --tag arcface --lora-checkpoint savedModels/dino_lora_arcface.pth
  python eval_all_sets.py --sets eval_video          # single set
"""

import os
import json
import time
import random
import argparse

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--sets",       nargs="+", default=["eval_video", "eval_real"])
ap.add_argument("--index",      default="savedModels/dino_index_lora.faiss")
ap.add_argument("--meta",       default="savedModels/dino_meta_lora.json")
ap.add_argument("--tta-copies", type=int, default=0)
ap.add_argument("--top-k",      type=int, default=5)
ap.add_argument("--lora-checkpoint", default="savedModels/dino_lora_holdout.pth",
                help="Must match --index: the index and the query encoder "
                     "have to be the same embedding.")
ap.add_argument("--pooling",    default=None, help="Override DINOv2Extractor pooling")
ap.add_argument("--tag",        default="")
ap.add_argument("--verbose",    action="store_true", help="Print per-crop rows")
ap.add_argument("--history",    default="eval_history.jsonl")
args = ap.parse_args()


# ---------------------------------------------------------------------------
# Index vectors as a numpy memmap.
#
# faiss and torch/MPS cannot coexist in one process on macOS — importing faiss
# and later running a DINOv2 forward pass segfaults.  So the faiss -> numpy
# export runs in a throwaway subprocess and this process only ever sees the
# .npy file.  Cosine search is then a plain matmul (the index is FlatIP over
# L2-normalised vectors, so inner product == cosine).
# ---------------------------------------------------------------------------
def load_vectors(index_path):
    cache = index_path + ".npy"
    if not (os.path.exists(cache)
            and os.path.getmtime(cache) >= os.path.getmtime(index_path)):
        import subprocess, sys
        print(f"exporting {index_path} -> {cache} (subprocess)...", flush=True)
        subprocess.run(
            [sys.executable, "-c",
             "import sys, numpy as np, faiss;"
             "idx = faiss.read_index(sys.argv[1]);"
             "np.save(sys.argv[2], idx.reconstruct_n(0, idx.ntotal))",
             index_path, cache],
            check=True)
    return np.load(cache, mmap_mode="r")


VEC = load_vectors(args.index)
meta = json.load(open(args.meta))
names = [m["card_name"] for m in meta]
assert len(names) == VEC.shape[0], f"meta/index mismatch: {len(names)} vs {VEC.shape[0]}"

import cv2
from PIL import Image, ImageEnhance
from yugioh_utils import DINOv2Extractor

# "" means the frozen base model, matching recognize_video.py's --lora-checkpoint
kw = {"lora_checkpoint": args.lora_checkpoint or None}
if args.pooling:
    kw["pooling"] = args.pooling
extractor = DINOv2Extractor(**kw)


def base_name(folder):
    p = folder.split("-")
    while p and p[-1].isdigit():
        p.pop()
    return "-".join(p).lower()


bases = np.array([base_name(n) for n in names])
index_bases = set(bases.tolist())


def search(emb, k):
    sims = VEC @ emb
    top = np.argpartition(-sims, k)[:k]
    return top[np.argsort(-sims[top])], sims


def top_cards(sims, k):
    """The k best distinct cards, each scored by its best index row.

    The index holds ~6 augmented rows per card, so the k best *rows* are usually
    art variants of one or two cards. Collapsing to cards first is what makes
    top-k here the same metric eval_wcs.py / eval_whiten.py report.
    """
    out = []
    for i in np.argsort(-sims):
        b = bases[i]
        if b not in out:
            out.append(b)
            if len(out) == k:
                break
    return out


def tta_embed(bgr, n):
    embs = [extractor.extract_array(bgr)]
    h, w = bgr.shape[:2]
    for _ in range(n):
        aug = cv2.warpAffine(
            bgr, cv2.getRotationMatrix2D((w / 2, h / 2), random.uniform(-10, 10), 1.0),
            (w, h), borderMode=cv2.BORDER_REFLECT_101)
        pil = Image.fromarray(cv2.cvtColor(aug, cv2.COLOR_BGR2RGB))
        pil = ImageEnhance.Brightness(pil).enhance(random.uniform(0.80, 1.20))
        pil = ImageEnhance.Contrast(pil).enhance(random.uniform(0.85, 1.15))
        embs.append(extractor.extract_array(cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)))
    v = np.mean(embs, axis=0)
    n_ = np.linalg.norm(v)
    return (v / n_ if n_ else v).astype(np.float32)


def run_set(setdir):
    manifest = json.load(open(os.path.join(setdir, "manifest.json")))
    crops = os.path.join(setdir, "crops")
    random.seed(0)
    n_ok = t1 = t5 = 0
    ranks, rows = [], []
    for m in manifest:
        gt = base_name(m["label"] + "-0-0")
        if gt not in index_bases:
            rows.append({"file": m["file"], "truth": m["label"],
                         "pred": "-", "sim": 0.0, "t1": False, "t5": False,
                         "rank": None, "in_index": False})
            continue
        n_ok += 1
        emb = tta_embed(cv2.imread(os.path.join(crops, m["file"])), args.tta_copies)
        top, sims = search(emb, args.top_k)
        pb = top_cards(sims, args.top_k)
        ok1, ok5 = pb[0] == gt, gt in pb
        t1 += ok1; t5 += ok5
        rank = int((sims > sims[np.where(bases == gt)[0]].max()).sum()) + 1
        ranks.append(rank)
        rows.append({"file": m["file"], "truth": m["label"], "pred": names[top[0]],
                     "sim": round(float(sims[top[0]]), 3), "t1": bool(ok1),
                     "t5": bool(ok5), "rank": rank, "in_index": True})
    return {
        "set": setdir, "total": len(manifest), "scoreable": n_ok,
        "top1": t1, "top5": t5,
        "top1_pct": 100 * t1 / n_ok if n_ok else 0.0,
        "top5_pct": 100 * t5 / n_ok if n_ok else 0.0,
        "median_rank": float(np.median(ranks)) if ranks else None,
        "rows": rows,
    }


results = [run_set(s) for s in args.sets if os.path.isdir(s)]

tag = f" [{args.tag}]" if args.tag else ""
print(f"\n=== eval_all_sets{tag} ===")
print(f"index={args.index} ({VEC.shape[0]} vecs)  pooling={extractor.pooling}  "
      f"tta={args.tta_copies}  lora={args.lora_checkpoint or 'none'}")
print()
print(f"{'set':<14} {'crops':>6} {'score':>6} {'top1':>13} {'top5':>13} {'med_rank':>9}")
print("-" * 68)
agg_ok = agg_t1 = agg_t5 = 0
all_ranks = []
for r in results:
    print(f"{r['set']:<14} {r['total']:>6} {r['scoreable']:>6} "
          f"{r['top1']:>4}/{r['scoreable']:<3} {r['top1_pct']:>5.1f}% "
          f"{r['top5']:>4}/{r['scoreable']:<3} {r['top5_pct']:>5.1f}% "
          f"{(r['median_rank'] if r['median_rank'] is not None else 0):>9.0f}")
    agg_ok += r["scoreable"]; agg_t1 += r["top1"]; agg_t5 += r["top5"]
    all_ranks += [x["rank"] for x in r["rows"] if x["rank"]]
print("-" * 68)
if agg_ok:
    print(f"{'OVERALL':<14} {sum(r['total'] for r in results):>6} {agg_ok:>6} "
          f"{agg_t1:>4}/{agg_ok:<3} {100*agg_t1/agg_ok:>5.1f}% "
          f"{agg_t5:>4}/{agg_ok:<3} {100*agg_t5/agg_ok:>5.1f}% "
          f"{np.median(all_ranks):>9.0f}")

if args.verbose:
    for r in results:
        print(f"\n--- {r['set']} ---")
        for x in r["rows"]:
            mark = "Y" if x["t1"] else ("5" if x["t5"] else ".")
            extra = "" if x["in_index"] else "  (not in index)"
            print(f"  {mark} {x['file']:<28} {x['truth']:<30} -> "
                  f"{x['pred']:<34} {x['sim']:<6} rank={x['rank']}{extra}")

# Per-card breakdown helps spot which cards are systematically failing
print("\nper-card top-1:")
from collections import defaultdict
per = defaultdict(lambda: [0, 0])
for r in results:
    for x in r["rows"]:
        if x["in_index"]:
            per[x["truth"]][1] += 1
            per[x["truth"]][0] += x["t1"]
for card, (h, n) in sorted(per.items(), key=lambda kv: kv[1][0] / kv[1][1]):
    print(f"  {card:<34} {h}/{n}  {100*h/n:>5.1f}%")

rec = {
    "ts": time.strftime("%Y-%m-%d %H:%M:%S"), "tag": args.tag,
    "index": args.index, "n_vectors": int(VEC.shape[0]),
    "pooling": extractor.pooling, "tta": args.tta_copies,
    "lora": args.lora_checkpoint,
    "overall_top1_pct": round(100 * agg_t1 / agg_ok, 2) if agg_ok else 0,
    "overall_top5_pct": round(100 * agg_t5 / agg_ok, 2) if agg_ok else 0,
    "median_rank": float(np.median(all_ranks)) if all_ranks else None,
    "sets": [{k: v for k, v in r.items() if k != "rows"} for r in results],
}
with open(args.history, "a") as f:
    f.write(json.dumps(rec) + "\n")
print(f"\nappended to {args.history}")
