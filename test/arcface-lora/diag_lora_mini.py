#!/usr/bin/env python3
"""
Early signal on whether an ArcFace/LoRA checkpoint is worth a full index rebuild.

A LoRA checkpoint cannot be evaluated against the existing index: that index was
embedded with the base model, so query and index vectors live in different
spaces.  Rebuilding the full 88k-vector index takes ~50 min per checkpoint, so
instead we build a mini-index (the eval sets' ground-truth cards plus N random
distractors) with the SAME model used for the queries, and compare base vs LoRA
on identical data.

Usage:
  python diag_lora_mini.py --lora savedModels/dino_lora_arcface.pth
  python diag_lora_mini.py --lora ... --distractors 4000
"""

# Allow running from this subdirectory: resolve everything against the repo root.
import os as _os, sys as _sys
_REPO = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
_sys.path.insert(0, _REPO)
_os.chdir(_REPO)

import os
import json
import random
import argparse

import numpy as np
import cv2
import torch
from PIL import Image

from yugioh_utils import _dino_prep, DINOv2Extractor

ap = argparse.ArgumentParser()
ap.add_argument("--lora",        default="savedModels/dino_lora_arcface.pth")
ap.add_argument("--card-db",     default="cardDatabaseFull")
ap.add_argument("--sets",        nargs="+", default=["eval_video", "eval_real"])
ap.add_argument("--distractors", type=int, default=2000)
ap.add_argument("--seed",        type=int, default=0)
args = ap.parse_args()


def base_of(folder):
    p = folder.split("-")
    while p and p[-1].isdigit():
        p.pop()
    return "-".join(p).lower()


folders = [f for f in os.listdir(args.card_db)
           if os.path.isdir(os.path.join(args.card_db, f))]
by_base = {}
for f in folders:
    by_base.setdefault(base_of(f), []).append(f)


def first_img(folder):
    d = os.path.join(args.card_db, folder)
    for fn in sorted(os.listdir(d)):
        if fn.lower().endswith((".jpg", ".jpeg", ".png")):
            return os.path.join(d, fn)


# Collect queries from every eval set
queries = []      # (setname, file, path, gt_base)
for s in args.sets:
    mp = os.path.join(s, "manifest.json")
    if not os.path.exists(mp):
        continue
    for m in json.load(open(mp)):
        gt = base_of(m["label"] + "-0-0")
        if gt in by_base:
            queries.append((s, m["file"], os.path.join(s, "crops", m["file"]), gt))

truth_bases = sorted({q[3] for q in queries})
print(f"{len(queries)} queries, {len(truth_bases)} unique cards")

random.seed(args.seed)
truth_folders = [f for b in truth_bases for f in by_base[b]]
pool = [f for f in folders if base_of(f) not in set(truth_bases)]
mini = truth_folders + random.sample(pool, min(args.distractors, len(pool)))
mini = [(f, first_img(f)) for f in mini]
mini = [(f, p) for f, p in mini if p]
mini_bases = np.array([base_of(f) for f, _ in mini])
print(f"mini-index: {len(mini)} cards ({len(truth_folders)} truth variants)\n")

db_pils = [Image.open(p).convert("RGB") for _, p in mini]
q_pils = [Image.fromarray(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB))
          for _, _, p, _ in queries]


@torch.no_grad()
def embed_all(extractor, pils, bs=32):
    out = []
    for i in range(0, len(pils), bs):
        t = torch.cat([_dino_prep(p) for p in pils[i:i + bs]]).to(extractor.device)
        h = extractor.model(pixel_values=t).last_hidden_state
        out.append(extractor._pool(h).cpu().numpy())
    return np.concatenate(out, 0)


def score(tag, lora):
    ex = DINOv2Extractor(lora_checkpoint=lora)
    DB = embed_all(ex, db_pils)
    Q = embed_all(ex, q_pils)
    per_set = {}
    ranks = []
    for qi, (s, fname, _, gt) in enumerate(queries):
        sims = DB @ Q[qi]
        is_t = mini_bases == gt
        order = np.argsort(-sims)
        rank = int(np.where(is_t[order])[0][0]) + 1
        ranks.append(rank)
        d = per_set.setdefault(s, {"n": 0, "t1": 0, "t5": 0, "ranks": []})
        d["n"] += 1
        d["t1"] += rank == 1
        d["t5"] += rank <= 5
        d["ranks"].append(rank)
    print(f"--- {tag} ---")
    for s, d in per_set.items():
        print(f"  {s:<12} top1 {d['t1']:>3}/{d['n']:<3} {100*d['t1']/d['n']:>5.1f}%   "
              f"top5 {100*d['t5']/d['n']:>5.1f}%   median_rank {np.median(d['ranks']):>5.0f}")
    t1 = sum(d["t1"] for d in per_set.values())
    n = sum(d["n"] for d in per_set.values())
    print(f"  {'OVERALL':<12} top1 {t1:>3}/{n:<3} {100*t1/n:>5.1f}%   "
          f"median_rank {np.median(ranks):>5.0f}\n")
    del ex
    return 100 * t1 / n, float(np.median(ranks))


base_acc, base_rank = score("BASE (frozen DINOv2)", None)
lora_acc, lora_rank = score(f"LoRA ({args.lora})", args.lora)

print(f"{'':<10} {'top1':>8} {'med_rank':>10}")
print(f"{'base':<10} {base_acc:>7.1f}% {base_rank:>10.0f}")
print(f"{'lora':<10} {lora_acc:>7.1f}% {lora_rank:>10.0f}")
print(f"{'delta':<10} {lora_acc-base_acc:>+7.1f}pp {lora_rank-base_rank:>+10.0f}")
print("\nVerdict:", "LoRA better — worth a full index rebuild"
      if lora_acc > base_acc else "LoRA not better on this mini-index")
