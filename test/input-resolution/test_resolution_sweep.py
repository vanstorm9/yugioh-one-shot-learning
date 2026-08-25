#!/usr/bin/env python3
"""
Does feeding DINOv2 more than 224x224 help?

Motivation: every crop is resized to 224x224, which squeezes an 813x1185 scan's
~602x83 title strip down to roughly 170x15 and destroys fine art detail.  DINOv2
is a ViT with patch size 14 and interpolates its position embeddings, so it
accepts larger inputs — and its own config.image_size is 518, meaning 224 runs
the model well below its native resolution.

Both sides must match: a query embedded at 448 cannot be compared against an
index built at 224.  Rebuilding the real 88k-vector index takes ~50 min per
resolution, so this uses a mini-index (eval ground-truth cards + N distractors)
embedded at the same resolution as the queries.  Rank within the mini-index is a
proxy for rank within the full index and each resolution takes a couple of
minutes.

Also reports throughput, since attention cost grows quadratically in patch count
(224 -> 256 patches, 448 -> 1024) and this runs per detected card per frame.

Usage:
  python test_resolution_sweep.py
  python test_resolution_sweep.py --res 224 448 --distractors 4000
"""

import os
import sys
import json
import time
import random
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
os.chdir(REPO)

ap = argparse.ArgumentParser()
ap.add_argument("--res",         type=int, nargs="+", default=[224, 336, 448])
ap.add_argument("--distractors", type=int, default=2000)
ap.add_argument("--sets",        nargs="+", default=["eval_video", "eval_real"])
ap.add_argument("--seed",        type=int, default=0)
args = ap.parse_args()

OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

import cv2
import torch
import torch.nn.functional as F
import torchvision.transforms as TT
from PIL import Image
from yugioh_utils import DINOv2Extractor, _IMAGENET_MEAN, _IMAGENET_STD


def base_of(folder):
    p = folder.split("-")
    while p and p[-1].isdigit():
        p.pop()
    return "-".join(p).lower()


CARD_DB = "cardDatabaseFull"
folders = [f for f in os.listdir(CARD_DB)
           if os.path.isdir(os.path.join(CARD_DB, f))]
by_base = {}
for f in folders:
    by_base.setdefault(base_of(f), []).append(f)


def first_img(folder):
    d = os.path.join(CARD_DB, folder)
    for fn in sorted(os.listdir(d)):
        if fn.lower().endswith((".jpg", ".jpeg", ".png")):
            return os.path.join(d, fn)


queries = []
for s in args.sets:
    mp = os.path.join(s, "manifest.json")
    if not os.path.exists(mp):
        continue
    for m in json.load(open(mp)):
        gt = base_of(m["label"] + "-0-0")
        if gt in by_base:
            queries.append((s, m["file"], os.path.join(s, "crops", m["file"]), gt))

truth_bases = sorted({q[3] for q in queries})
print(f"{len(queries)} queries over {len(truth_bases)} cards")

random.seed(args.seed)
truth_folders = [f for b in truth_bases for f in by_base[b]]
pool = [f for f in folders if base_of(f) not in set(truth_bases)]
mini = truth_folders + random.sample(pool, min(args.distractors, len(pool)))
mini = [(f, first_img(f)) for f in mini]
mini = [(f, p) for f, p in mini if p]
mini_bases = np.array([base_of(f) for f, _ in mini])
print(f"mini-index: {len(mini)} cards\n")

print("loading images...", flush=True)
db_pils = [Image.open(p).convert("RGB") for _, p in mini]
q_pils = [Image.fromarray(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB))
          for _, _, p, _ in queries]
print("done\n")

extractor = DINOv2Extractor()
model, device = extractor.model, extractor.device


def transform_for(res):
    return TT.Compose([
        TT.Resize((res, res)),
        TT.ToTensor(),
        TT.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
    ])


@torch.no_grad()
def embed(pils, res, bs=None):
    """cls+patch pooling, matching DINOv2Extractor._pool."""
    if bs is None:                       # keep memory sane at high res
        bs = max(2, int(32 * (224 / res) ** 2))
    tf = transform_for(res)
    outs = []
    for i in range(0, len(pils), bs):
        t = torch.cat([tf(p).unsqueeze(0) for p in pils[i:i + bs]]).to(device)
        h = model(pixel_values=t).last_hidden_state
        v = F.normalize(h[:, 0, :], dim=1) + F.normalize(h[:, 1:, :].mean(1), dim=1)
        outs.append(F.normalize(v, p=2, dim=1).cpu().numpy())
    return np.concatenate(outs, 0)


rows = []
print(f"{'res':>5} {'patches':>8} {'top1':>7} {'top5':>7} {'med_rank':>9} "
      f"{'true_sim':>9} {'margin':>8} {'ms/img':>8}")
print("-" * 68)

per_set_all = {}
for res in args.res:
    t0 = time.perf_counter()
    DB = embed(db_pils, res)
    Q = embed(q_pils, res)
    dt = (time.perf_counter() - t0) / (len(db_pils) + len(q_pils)) * 1000

    ranks, t1, t5, sims_t, margins = [], 0, 0, [], []
    per_set = {}
    for qi, (s, fname, _, gt) in enumerate(queries):
        sims = DB @ Q[qi]
        is_t = mini_bases == gt
        order = np.argsort(-sims)
        r = int(np.where(is_t[order])[0][0]) + 1
        ranks.append(r); t1 += r == 1; t5 += r <= 5
        st = float(sims[is_t].max()); sw = float(sims[~is_t].max())
        sims_t.append(st); margins.append(st - sw)
        d = per_set.setdefault(s, {"n": 0, "t1": 0, "ranks": []})
        d["n"] += 1; d["t1"] += r == 1; d["ranks"].append(r)
    per_set_all[res] = per_set

    n = len(queries)
    print(f"{res:>5} {(res//14)**2:>8} {100*t1/n:>6.1f}% {100*t5/n:>6.1f}% "
          f"{np.median(ranks):>9.0f} {np.mean(sims_t):>9.4f} "
          f"{np.mean(margins):>+8.4f} {dt:>8.1f}")
    rows.append({"res": res, "patches": (res // 14) ** 2,
                 "top1": 100 * t1 / n, "top5": 100 * t5 / n,
                 "median_rank": float(np.median(ranks)),
                 "true_sim": float(np.mean(sims_t)),
                 "margin": float(np.mean(margins)), "ms_per_img": dt,
                 "per_set": {k: 100 * v["t1"] / v["n"] for k, v in per_set.items()}})

print("\n=== per-set top-1 ===")
sets = sorted({q[0] for q in queries})
print(f"{'res':>5} " + "".join(f"{s:>14}" for s in sets))
print("-" * (5 + 14 * len(sets)))
for res in args.res:
    line = f"{res:>5} "
    for s in sets:
        d = per_set_all[res][s]
        line += f"{100*d['t1']/d['n']:>13.1f}%"
    print(line)

json.dump(rows, open(os.path.join(OUT, "resolution_sweep.json"), "w"), indent=2)

best = max(rows, key=lambda r: (r["top1"], -r["median_rank"]))
b224 = next(r for r in rows if r["res"] == 224)
print(f"\nbest: {best['res']}px  top1 {best['top1']:.1f}%  "
      f"median rank {best['median_rank']:.0f}  ({best['ms_per_img']:.0f} ms/img)")
print(f"vs 224: top1 {best['top1']-b224['top1']:+.1f}pp, "
      f"rank {best['median_rank']-b224['median_rank']:+.0f}, "
      f"cost x{best['ms_per_img']/b224['ms_per_img']:.1f}")
print(f"\nwrote {os.path.join(OUT, 'resolution_sweep.json')}")
