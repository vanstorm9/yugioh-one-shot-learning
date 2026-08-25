#!/usr/bin/env python3
"""
Diagnostic: pick the crop geometry + pooling that best aligns webcam crops with
clean database scans, with BOTH sides using the same configuration.

Building the full 66k-vector index per candidate would take ~45 min each, so we
build a mini-index instead: the ground-truth cards from the eval set plus N
random distractor cards.  Rank within the mini-index is a proxy for rank within
the full index, and each candidate takes ~1 min.

Reports, per configuration:
  true_sim   mean cosine similarity to the best row of the true card
  rank       mean rank of the true card among distractors (1 = perfect)
  top1       fraction of crops where the true card ranks first
  margin     true_sim minus best-wrong-card sim (positive = separable)

Usage:
  python diag_matched_sweep.py --distractors 2000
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

ap = argparse.ArgumentParser()
ap.add_argument("--card-db",     default="cardDatabaseFull")
ap.add_argument("--evalset",     default="eval_video")
ap.add_argument("--distractors", type=int, default=2000)
ap.add_argument("--seed",        type=int, default=0)
args = ap.parse_args()

import cv2
import torch
import torch.nn.functional as F
from PIL import Image
from yugioh_utils import _dino_transform, DINOv2Extractor


def base_name(folder):
    parts = folder.split("-")
    while parts and parts[-1].isdigit():
        parts.pop()
    return "-".join(parts).lower()


# ---------------------------------------------------------------------------
# Collect eval crops and their ground-truth card folders
# ---------------------------------------------------------------------------
manifest = json.load(open(os.path.join(args.evalset, "manifest.json")))
all_folders = sorted(os.listdir(args.card_db))
by_base = {}
for f in all_folders:
    by_base.setdefault(base_name(f), []).append(f)

samples = []
for m in manifest:
    gt = base_name(m["label"] + "-0-0")
    if gt in by_base:
        samples.append((m["file"], gt))

print(f"{len(samples)}/{len(manifest)} eval crops have their card in the DB")
if not samples:
    raise SystemExit("No scoreable crops — run the DB download first.")

truth_bases = sorted({gt for _, gt in samples})
print(f"{len(truth_bases)} unique ground-truth cards: {truth_bases}\n")

# Mini-index membership: all variants of the truth cards + random distractors
random.seed(args.seed)
truth_folders = [f for b in truth_bases for f in by_base[b]]
pool = [f for f in all_folders if base_name(f) not in set(truth_bases)]
distractors = random.sample(pool, min(args.distractors, len(pool)))
mini = truth_folders + distractors
print(f"mini-index: {len(truth_folders)} truth variants + {len(distractors)} distractors "
      f"= {len(mini)} cards\n")


def first_image(folder):
    d = os.path.join(args.card_db, folder)
    for fn in sorted(os.listdir(d)):
        if fn.lower().endswith((".jpg", ".jpeg", ".png")):
            return os.path.join(d, fn)
    return None


mini_paths = [(f, first_image(f)) for f in mini]
mini_paths = [(f, p) for f, p in mini_paths if p]
mini_bases = np.array([base_name(f) for f, _ in mini_paths])

extractor = DINOv2Extractor()
model, device = extractor.model, extractor.device


def crop_frac(img_pil, top, bot, left, right):
    w, h = img_pil.size
    return img_pil.crop((int(left * w), int(top * h), int(right * w), int(bot * h)))


CROPS = {
    "full            ": lambda im: im,
    "20-70 / 20-80   ": lambda im: crop_frac(im, .20, .70, .20, .80),
    "05-72 / 05-95   ": lambda im: crop_frac(im, .05, .72, .05, .95),
    "10-75 / 08-92   ": lambda im: crop_frac(im, .10, .75, .08, .92),
    "15-68 / 14-86   ": lambda im: crop_frac(im, .15, .68, .14, .86),
    "22-62 / 12-88   ": lambda im: crop_frac(im, .22, .62, .12, .88),
}
POOLS = ("cls", "patch", "cls+patch")


@torch.no_grad()
def embed_batch(pils, pooling, bs=32):
    outs = []
    for i in range(0, len(pils), bs):
        t = torch.cat([_dino_transform(p).unsqueeze(0) for p in pils[i:i + bs]]).to(device)
        h = model(pixel_values=t).last_hidden_state
        cls, patch = h[:, 0, :], h[:, 1:, :].mean(dim=1)
        if pooling == "cls":
            v = cls
        elif pooling == "patch":
            v = patch
        else:
            v = F.normalize(cls, dim=1) + F.normalize(patch, dim=1)
        outs.append(F.normalize(v, p=2, dim=1).cpu().numpy())
    return np.concatenate(outs, 0)


# Pre-load images once
print("loading images...", flush=True)
db_pils = [Image.open(p).convert("RGB") for _, p in mini_paths]
q_pils = [Image.fromarray(cv2.cvtColor(
    cv2.imread(os.path.join(args.evalset, "crops", f)), cv2.COLOR_BGR2RGB))
    for f, _ in samples]
print("done\n")

print(f"{'crop':<18} {'pool':<11} {'true_sim':>9} {'rank':>6} {'top1':>6} {'margin':>8}")
print("-" * 62)

results = []
for cname, cfn in CROPS.items():
    db_c = [cfn(p) for p in db_pils]
    q_c = [cfn(p) for p in q_pils]
    for pooling in POOLS:
        DB = embed_batch(db_c, pooling)
        Q = embed_batch(q_c, pooling)
        sims_t, ranks, margins, hits = [], [], [], 0
        for qi, (fname, gt) in enumerate(samples):
            sims = DB @ Q[qi]
            is_true = mini_bases == gt
            st = float(sims[is_true].max())
            sw = float(sims[~is_true].max())
            order = np.argsort(-sims)
            rank = int(np.where(is_true[order])[0][0]) + 1
            sims_t.append(st); ranks.append(rank); margins.append(st - sw)
            hits += rank == 1
        row = (cname, pooling, np.mean(sims_t), np.mean(ranks),
               hits / len(samples), np.mean(margins))
        results.append(row)
        print(f"{row[0]:<18} {row[1]:<11} {row[2]:>9.4f} {row[3]:>6.1f} "
              f"{100*row[4]:>5.0f}% {row[5]:>+8.4f}")

best = max(results, key=lambda r: (r[4], r[5]))
print(f"\nBest: crop='{best[0].strip()}' pool={best[1]}  "
      f"top1={100*best[4]:.0f}%  rank={best[3]:.1f}  margin={best[5]:+.4f}")
print(f"(mini-index of {len(mini_paths)} cards; ranks scale roughly "
      f"×{len(all_folders)/len(mini_paths):.0f} for the full DB)")
