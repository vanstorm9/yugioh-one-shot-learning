#!/usr/bin/env python3
"""
Score one embedding on eval_youtube_wcs (WCS 2025 final overhead cam).

Reports top-1/top-5 per frame and per track (mean of the track's whitened
query embeddings), raw and PCA-whitened (d=768, p=0.5, the eval_whiten.py
winner), over the full gallery and restricted to the two finalists'
decklists. Also buckets the ground-truth rank of every miss, which says
whether a re-ranker over the top-k could recover it.

  python eval_wcs.py --index savedModels/dino_index_lora.faiss \
      --meta savedModels/dino_meta_lora.json --ckpt savedModels/dino_lora_holdout.pth
  python eval_wcs.py --index savedModels/dino_index_base.faiss \
      --meta savedModels/dino_meta_base.json --ckpt none
"""
import os
import sys
import json
import argparse
import subprocess
from collections import defaultdict

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--set",   default="eval_youtube_wcs")
ap.add_argument("--index", default="savedModels/dino_index_lora.faiss")
ap.add_argument("--meta",  default="savedModels/dino_meta_lora.json")
ap.add_argument("--ckpt",  default="savedModels/dino_lora_holdout.pth",
                help="LoRA checkpoint matching --index; 'none' for the frozen base.")
ap.add_argument("--decklists", default="/tmp/ytpilot/decklists.json")
ap.add_argument("--tag",   default="")
ap.add_argument("--out",   default=None, help="Append a JSON result line here.")
ap.add_argument("--verbose", action="store_true", help="Print per-track predictions.")
ap.add_argument("--grey-world", action="store_true",
                help="White-balance each crop (per-channel mean to grey) before embedding.")
ap.add_argument("--preproc", default="none",
                help="photometric.py chain applied to each query crop, e.g. spec+gw+clahe.")
args = ap.parse_args()
CKPT = None if args.ckpt.lower() in ("", "none") else args.ckpt


def load_vectors(index_path):
    # faiss and torch/MPS segfault in one process on macOS; export in a subprocess.
    cache = index_path + ".npy"
    if not (os.path.exists(cache)
            and os.path.getmtime(cache) >= os.path.getmtime(index_path)):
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


def l2(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


VEC = np.asarray(load_vectors(args.index), dtype=np.float32)
meta = json.load(open(args.meta))
assert len(meta) == VEC.shape[0]
row_base = np.array([base_name(m["card_name"]) for m in meta])
vocab = sorted(set(row_base.tolist()))
vidx = {b: i for i, b in enumerate(vocab)}
inv = np.array([vidx[b] for b in row_base])

# YGOProDeck lists reprinted staples under passcode+1 (Ash 14558128 vs our
# 14558127), so entries it couldn't map to a folder are matched on id or id-1.
by_code = {f.rsplit("-", 1)[-1]: f for f in os.listdir("cardDatabaseFull")}
decks = json.load(open(args.decklists))
deck_cards = set()
for c in (c for d in decks.values() for part in d.values() for c in part):
    folder = c["folder"] or by_code.get(c["id"]) or by_code.get(str(int(c["id"]) - 1))
    if folder:
        deck_cards.add(base_name(folder))
deck_mask = np.array([b in deck_cards for b in vocab])

rng = np.random.default_rng(0)
fit = VEC[rng.choice(len(VEC), size=min(40000, len(VEC)), replace=False)].astype(np.float64)
mean = fit.mean(axis=0)
eigval, eigvec = np.linalg.eigh(np.cov((fit - mean).T))
W = (eigvec / np.sqrt(eigval + 1e-6)).astype(np.float32)

import cv2
import photometric
from yugioh_utils import DINOv2Extractor
EXT = DINOv2Extractor(lora_checkpoint=CKPT)

def grey_world(img):
    f = img.astype(np.float32)
    f *= f.mean() / (f.reshape(-1, 3).mean(axis=0) + 1e-6)
    return np.clip(f, 0, 255).astype(np.uint8)


def load_crop(name):
    img = cv2.imread(os.path.join(args.set, "crops", name))
    img = grey_world(img) if args.grey_world else img
    return photometric.apply(img, args.preproc)


manifest = json.load(open(os.path.join(args.set, "manifest.json")))
Q = np.asarray([EXT.extract_array(load_crop(m["file"])) for m in manifest], dtype=np.float32)
GT = np.array([vidx[base_name(m["label"] + "-0-0")] for m in manifest])
tracks = defaultdict(list)
for i, m in enumerate(manifest):
    tracks[m.get("track", i)].append(i)


def card_scores(G, q):
    best = np.full(len(vocab), -np.inf, dtype=np.float32)
    np.maximum.at(best, inv, G @ q)
    return best


def score(G, Qs, gts, restrict):
    t1 = t5 = 0
    ranks = []
    for q, gt in zip(Qs, gts):
        s = card_scores(G, q)
        if restrict:
            s = np.where(deck_mask, s, -np.inf)
        rank = int((s > s[gt]).sum())
        ranks.append(rank)
        t1 += rank == 0
        t5 += rank < 5
    n = len(gts)
    return {"n": n, "top1": 100 * t1 / n, "top5": 100 * t5 / n, "ranks": ranks}


result = {"tag": args.tag, "index": args.index, "ckpt": CKPT, "rows": {}}
for emb, (G, Qe) in {"raw": (l2(VEC), l2(Q)),
                     "whiten": (l2((VEC - mean) @ W), l2((Q - mean) @ W))}.items():
    Qp = l2(np.stack([Qe[ix].mean(axis=0) for ix in tracks.values()]))
    gp = np.array([GT[ix[0]] for ix in tracks.values()])
    for restrict in (False, True):
        scope = "deck" if restrict else "full"
        result["rows"][f"{emb}/{scope}/frame"] = score(G, Qe, GT, restrict)
        result["rows"][f"{emb}/{scope}/track"] = score(G, Qp, gp, restrict)

print(f"\n{args.tag or args.index}  ({len(Q)} frames, {len(tracks)} tracks, "
      f"{deck_mask.sum()} deck cards)")
for k, r in result["rows"].items():
    miss = [x for x in r["ranks"] if x > 0]
    buckets = (f"miss rank <10:{sum(x < 10 for x in miss)} <100:{sum(10 <= x < 100 for x in miss)} "
               f">=100:{sum(x >= 100 for x in miss)}")
    print(f"  {k:<20} top1 {r['top1']:5.1f}%  top5 {r['top5']:5.1f}%  (n={r['n']})  {buckets}")
if args.verbose:
    Gw, Qw = l2((VEC - mean) @ W), l2((Q - mean) @ W)
    print("\n  whitened full-gallery track predictions (truth -> top-3):")
    for t, ix in tracks.items():
        s = card_scores(Gw, l2(Qw[ix].mean(axis=0)))
        top = [vocab[j] for j in np.argsort(-s)[:3]]
        print(f"  #{t:<3} {vocab[GT[ix[0]]][:28]:<28} rank {int((s > s[GT[ix[0]]]).sum()):>5}  -> {', '.join(top)}")
if args.out:
    with open(args.out, "a") as f:
        f.write(json.dumps(result) + "\n")
