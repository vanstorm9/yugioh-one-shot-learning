#!/usr/bin/env python3
"""
Diagnostic: which crop geometry / embedding pooling best aligns a webcam card
crop with the clean database scan of the same card?

For each candidate configuration we report, over the labelled eval crops whose
ground-truth card IS in the index:
  - mean similarity to the best matching row of the TRUE card
  - mean rank of the true card (lower is better)
  - top-1 accuracy

This isolates crop/pooling choices from everything else in the pipeline.

Usage:
  python diag_crop_sweep.py
"""

# Allow running from this subdirectory: resolve everything against the repo root.
import os as _os, sys as _sys
_REPO = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
_sys.path.insert(0, _REPO)
_os.chdir(_REPO)

import json
import numpy as np

# faiss vectors first (before torch)
VEC = np.load("savedModels/dino_index.faiss.npy")
meta = json.load(open("savedModels/dino_meta.json"))
names = [m["card_name"] for m in meta]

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


bases = np.array([base_name(n) for n in names])

manifest = json.load(open("eval_video/manifest.json"))
index_bases = set(bases)
samples = [m for m in manifest if base_name(m["label"] + "-0-0") in index_bases]
print(f"{len(samples)} scoreable crops\n")

extractor = DINOv2Extractor()
model, device = extractor.model, extractor.device


# --- crop variants ---------------------------------------------------------
def crop_frac(img_pil, top, bot, left, right):
    w, h = img_pil.size
    return img_pil.crop((int(left * w), int(top * h), int(right * w), int(bot * h)))


CROPS = {
    "full-box            ": lambda im: im,
    "old  20-70 / 20-80  ": lambda im: crop_frac(im, .20, .70, .20, .80),
    "new  05-72 / 05-95  ": lambda im: crop_frac(im, .05, .72, .05, .95),
    "art-only 22-62/12-88": lambda im: crop_frac(im, .22, .62, .12, .88),
    "top-half 02-55/02-98": lambda im: crop_frac(im, .02, .55, .02, .98),
    "name+art 04-64/04-96": lambda im: crop_frac(im, .04, .64, .04, .96),
}


# --- pooling variants ------------------------------------------------------
@torch.no_grad()
def embed(img_pil, pooling):
    t = _dino_transform(img_pil).unsqueeze(0).to(device)
    out = model(pixel_values=t).last_hidden_state    # (1, 1+P, 768)
    cls = out[:, 0, :]
    patch = out[:, 1:, :].mean(dim=1)
    if pooling == "cls":
        v = cls
    elif pooling == "patch":
        v = patch
    else:                                            # cls+patch
        v = F.normalize(cls, dim=1) + F.normalize(patch, dim=1)
    return F.normalize(v, p=2, dim=1).squeeze(0).cpu().numpy()


print(f"{'crop':<22} {'pool':<11} {'true_sim':>9} {'true_rank':>10} {'top1':>6}")
print("-" * 64)

results = []
for cname, cfn in CROPS.items():
    for pooling in ("cls", "patch", "cls+patch"):
        sims_true, ranks, hits = [], [], 0
        for m in samples:
            gt = base_name(m["label"] + "-0-0")
            rows = np.where(bases == gt)[0]
            bgr = cv2.imread("eval_video/crops/" + m["file"])
            pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            e = embed(cfn(pil), pooling)
            sims = VEC @ e
            order = np.argsort(-sims)
            sims_true.append(float(sims[rows].max()))
            ranks.append(int(min(np.where(order == r)[0][0] for r in rows)))
            hits += bases[order[0]] == gt
        row = (cname, pooling, np.mean(sims_true), np.mean(ranks), hits / len(samples))
        results.append(row)
        print(f"{row[0]:<22} {row[1]:<11} {row[2]:>9.4f} {row[3]:>10.0f} {100*row[4]:>5.0f}%")

best = min(results, key=lambda r: r[3])
print(f"\nBest by mean rank: crop='{best[0].strip()}' pool={best[1]} "
      f"rank={best[3]:.0f} sim={best[2]:.4f} top1={100*best[4]:.0f}%")
