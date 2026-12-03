#!/usr/bin/env python3
"""
Event-level test on HELD-OUT tournament videos (mine_broadcast_crops.py --heldout).

An event is "card X was spotlighted"; it is a hit when any detector crop from the seconds after it is
recognised as X (top-1 over the full gallery). Labels come from the broadcast, not the model, so there
is no selection bias toward easy crops. Chance is ~crops/event / gallery cards (~0.6%).

  python eval_broadcast_events.py --ckpt savedModels/dino_lora_broadcast.pth [--gray]
"""
import argparse
import collections
import glob
import json
import os

import cv2
import numpy as np
import torch

from yugioh_utils import DINOv2Extractor, imgArrayToRGBTensor, imgPathToRGBTensor

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--mined", default=os.path.expanduser("~/data/yt_tournament/mined_heldout"))
ap.add_argument("--card-db", default="./cardDatabaseFull")
ap.add_argument("--gray", action="store_true", help="gray-world colour normalise queries")
a = ap.parse_args()


def key(n):
    p = n.split("-")
    while p and p[-1].isdigit():
        p.pop()
    return "-".join(p).lower()


def grayworld(im):
    f = im.astype(np.float32)
    m = f.reshape(-1, 3).mean(0)
    return np.clip(f * m.mean() / (m + 1e-6), 0, 255).astype(np.uint8)


ext = DINOv2Extractor(lora_checkpoint=None if a.ckpt == "none" else a.ckpt)


def embed(tensors, bs=64):
    return np.concatenate([ext.extract(torch.cat(tensors[i:i + bs])) for i in range(0, len(tensors), bs)])


paths = sorted(glob.glob(os.path.join(a.card_db, "*", "*.jpg")))
# Same card set as the shipped index (which drops the card-back placeholder entries).
served = {key(m["card_name"]) for m in json.load(open("savedModels/dino_meta_lora.json"))}
paths = [p for p in paths if key(p.split("/")[-2]) in served]
G = np.concatenate([embed([imgPathToRGBTensor(p) for p in paths[i:i + 512]]) for i in range(0, len(paths), 512)])
names = np.array([key(p.split("/")[-2]) for p in paths])
vocab = sorted(set(names)); vi = {b: i for i, b in enumerate(vocab)}; inv = np.array([vi[b] for b in names])
mu = G.mean(0, dtype=np.float64)
val, U = np.linalg.eigh(np.cov((G - mu).T))
W = (U / np.sqrt(val + 1e-6)).astype(np.float32)
wh = lambda x: (lambda y: y / np.linalg.norm(y, axis=-1, keepdims=True))(((x - mu) @ W).astype(np.float32))
Gw = wh(G)

rows = [json.loads(line) for line in open(os.path.join(a.mined, "crops.jsonl"))]
best_rank = {}
for s in range(0, len(rows), 256):
    chunk = rows[s:s + 256]
    ims = [cv2.imread(os.path.join(a.mined, r["file"])) for r in chunk]
    if a.gray:
        ims = [grayworld(im) for im in ims]
    Q = wh(embed([imgArrayToRGBTensor(im) for im in ims] + [imgArrayToRGBTensor(cv2.rotate(im, cv2.ROTATE_180)) for im in ims]))
    S = Q @ Gw.T
    for j, r in enumerate(chunk):
        gt = key(r["card"])
        if gt not in vi:
            continue
        b = np.full(len(vocab), -np.inf, np.float32)
        np.maximum.at(b, inv, np.maximum(S[j], S[j + len(chunk)]))
        k = (r["id"], r["event"], gt)
        best_rank[k] = min(best_rank.get(k, 1 << 30), int((b > b[vi[gt]]).sum()))

R = np.array(list(best_rank.values()))
per_vid = collections.defaultdict(list)
for (vid, _, _), rk in best_rank.items():
    per_vid[vid].append(rk)
print(f"{a.ckpt}{' +gray' if a.gray else ''}: {len(R)} held-out events, {len({k[2] for k in best_rank})} cards, "
      f"{len(rows)} crops, gallery {len(vocab)} cards")
print(f"  event hit@1 {100*np.mean(R==0):.1f}%  hit@5 {100*np.mean(R<5):.1f}%  median best rank {np.median(R):.0f}")
print("  per video hit@1: " + " ".join(f"{v}={100*np.mean(np.array(x)==0):.0f}%({len(x)})" for v, x in sorted(per_vid.items())))
