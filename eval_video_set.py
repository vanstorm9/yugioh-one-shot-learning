#!/usr/bin/env python3
"""
Score the classifier against the labelled video eval set.

Separates crops whose ground-truth card exists in the index (scoreable) from
those that do not (unattainable — no amount of tuning can fix them), and
reports top-1 / top-5 accuracy over the scoreable subset.

Search is done with a numpy matmul rather than faiss: the index is a FlatIP
over L2-normalised vectors, so cosine similarity is just a dot product, and
calling faiss after a torch/MPS forward pass segfaults on macOS.

Usage:
  python eval_video_set.py
  python eval_video_set.py --tta-copies 0                     # ablate TTA
  python eval_video_set.py --lora-checkpoint savedModels/dino_lora_arcface.pth
"""

import os
import json
import random
import argparse

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--evalset",    default="eval_video")
ap.add_argument("--index",      default="savedModels/dino_index.faiss")
ap.add_argument("--meta",       default="savedModels/dino_meta.json")
ap.add_argument("--tta-copies", type=int, default=5)
ap.add_argument("--top-k",      type=int, default=5)
ap.add_argument("--lora-checkpoint", default=None)
ap.add_argument("--tag",        default="", help="Label for this run in the output")
ap.add_argument("--quiet",      action="store_true", help="Summary only, no per-crop table")
args = ap.parse_args()


# ---------------------------------------------------------------------------
# Load index vectors as numpy FIRST — faiss must not be touched after torch.
# Cached alongside the index so repeated runs skip the reconstruct.
# ---------------------------------------------------------------------------
def load_index_vectors(index_path):
    cache = index_path + ".npy"
    if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(index_path):
        return np.load(cache)
    import faiss
    idx = faiss.read_index(index_path)
    V = idx.reconstruct_n(0, idx.ntotal)
    np.save(cache, V)
    return V


VEC = load_index_vectors(args.index)          # (N, 768) float32, L2-normalised
meta = json.load(open(args.meta))
names = [m["card_name"] for m in meta]
assert len(names) == VEC.shape[0], f"meta/index mismatch: {len(names)} vs {VEC.shape[0]}"

# Now it is safe to bring in torch / transformers.
import cv2
from PIL import Image, ImageEnhance
from yugioh_utils import DINOv2Extractor

extractor = DINOv2Extractor(lora_checkpoint=args.lora_checkpoint)


def base_name(card_folder):
    """Arcana-Knight-Joker-0-6150044 -> arcana-knight-joker"""
    parts = card_folder.split("-")
    while parts and parts[-1].isdigit():
        parts.pop()
    return "-".join(parts).lower()


index_bases = {base_name(n) for n in names}
pred_bases_all = np.array([base_name(n) for n in names])


def search(emb, k):
    """Cosine similarity search via matmul. emb: (768,) L2-normalised."""
    sims = VEC @ emb                       # (N,)
    top = np.argpartition(-sims, k)[:k]
    top = top[np.argsort(-sims[top])]
    return sims[top], top, sims


def top_cards(sims, k):
    """The k best distinct cards, each scored by its best index row.

    The index holds ~6 augmented rows per card, so the k best *rows* are usually
    art variants of one or two cards. Collapsing to cards first is what makes
    top-k here the same metric eval_wcs.py / eval_whiten.py report.
    """
    out = []
    for i in np.argsort(-sims):
        b = pred_bases_all[i]
        if b not in out:
            out.append(b)
            if len(out) == k:
                break
    return out


def tta_embed(crop_bgr, n_copies):
    embs = [extractor.extract_array(crop_bgr)]
    h, w = crop_bgr.shape[:2]
    for _ in range(n_copies):
        aug = crop_bgr.copy()
        M = cv2.getRotationMatrix2D((w / 2, h / 2), random.uniform(-10, 10), 1.0)
        aug = cv2.warpAffine(aug, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
        pil = Image.fromarray(cv2.cvtColor(aug, cv2.COLOR_BGR2RGB))
        pil = ImageEnhance.Brightness(pil).enhance(random.uniform(0.80, 1.20))
        pil = ImageEnhance.Contrast(pil).enhance(random.uniform(0.85, 1.15))
        embs.append(extractor.extract_array(cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)))
    avg = np.mean(embs, axis=0)
    n = np.linalg.norm(avg)
    return (avg / n if n > 0 else avg).astype(np.float32)


manifest  = json.load(open(os.path.join(args.evalset, "manifest.json")))
crops_dir = os.path.join(args.evalset, "crops")

random.seed(0)
n_scoreable = 0
top1_hits = top5_hits = 0
rows = []

for m in manifest:
    gt = base_name(m["label"] + "-0-0")
    crop = cv2.imread(os.path.join(crops_dir, m["file"]))
    emb = tta_embed(crop, args.tta_copies)
    sims, idxs, sims_all = search(emb, args.top_k)

    preds = [names[i] for i in idxs]
    pbases = top_cards(sims_all, args.top_k)
    top1_ok = pbases[0] == gt
    top5_ok = gt in pbases

    in_index = gt in index_bases
    if in_index:
        n_scoreable += 1
        top1_hits += top1_ok
        top5_hits += top5_ok

    rows.append({
        "file": m["file"], "truth": m["label"], "in_index": in_index,
        "pred": preds[0], "score": round(float(sims[0]), 3),
        "top1": bool(top1_ok), "top5": bool(top5_ok),
    })

tag = f" [{args.tag}]" if args.tag else ""
n_unatt = len(manifest) - n_scoreable
print(f"\n=== Video eval{tag} ===")
print(f"index={args.index}  tta={args.tta_copies}  lora={args.lora_checkpoint or 'none'}")
print(f"crops: {len(manifest)} total, {n_scoreable} scoreable, {n_unatt} unattainable\n")

if not args.quiet:
    print(f"{'file':<18} {'truth':<32} {'in_idx':<7} {'predicted':<36} {'sim':<6} t1 t5")
    print("-" * 110)
    for r in rows:
        flag = "" if r["in_index"] else "   <- unattainable"
        print(f"{r['file']:<18} {r['truth']:<32} {str(r['in_index']):<7} "
              f"{r['pred']:<36} {r['score']:<6} "
              f"{'Y' if r['top1'] else '.'}  {'Y' if r['top5'] else '.'}{flag}")
    print()

if n_scoreable:
    print(f"Scoreable subset ({n_scoreable} crops):")
    print(f"  top-1: {top1_hits}/{n_scoreable} = {100*top1_hits/n_scoreable:.1f}%")
    print(f"  top-5: {top5_hits}/{n_scoreable} = {100*top5_hits/n_scoreable:.1f}%")
else:
    print("No scoreable crops — every ground-truth card is missing from the index.")

if n_unatt:
    print(f"\nCeiling on full set: {n_scoreable}/{len(manifest)} = "
          f"{100*n_scoreable/len(manifest):.1f}%  (rest need database expansion)")

json.dump(rows, open(os.path.join(args.evalset, "last_eval.json"), "w"), indent=2)
