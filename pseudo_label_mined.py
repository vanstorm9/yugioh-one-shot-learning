#!/usr/bin/env python3
"""
Keep a mined broadcast crop (mine_broadcast_crops.py) only when the recognizer's top-1 over the FULL
gallery is the card the broadcast spotlighted for that event. Training-split videos only, so the
held-out test is untouched; the filter favours easy crops, which matters for evaluation, not training.

  python pseudo_label_mined.py --ckpt savedModels/dino_lora_broadcast.pth
Writes <mined>/pseudo.jsonl: {file, card, sim, margin}.
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np
import torch

from yugioh_utils import DINOv2Extractor, imgArrayToRGBTensor, imgPathToRGBTensor

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--mined", default=os.path.expanduser("~/data/yt_tournament/mined"))
ap.add_argument("--card-db", default="./cardDatabaseFull")
a = ap.parse_args()


def key(n):
    p = n.split("-")
    while p and p[-1].isdigit():
        p.pop()
    return "-".join(p).lower()


ext = DINOv2Extractor(lora_checkpoint=a.ckpt)


def embed(tensors, bs=64):
    return np.concatenate([ext.extract(torch.cat(tensors[i:i + bs])) for i in range(0, len(tensors), bs)])


paths = sorted(glob.glob(os.path.join(a.card_db, "*", "*.jpg")))
G = np.concatenate([embed([imgPathToRGBTensor(p) for p in paths[i:i + 512]]) for i in range(0, len(paths), 512)])
names = np.array([key(p.split("/")[-2]) for p in paths])
vocab = sorted(set(names)); vi = {b: i for i, b in enumerate(vocab)}; inv = np.array([vi[b] for b in names])
mu = G.mean(0, dtype=np.float64)
val, U = np.linalg.eigh(np.cov((G - mu).T))
W = (U / np.sqrt(val + 1e-6)).astype(np.float32)
wh = lambda x: (lambda y: y / np.linalg.norm(y, axis=-1, keepdims=True))(((x - mu) @ W).astype(np.float32))
Gw = wh(G)
print(f"gallery {len(paths)} images, {len(vocab)} cards", flush=True)

rows = [json.loads(line) for line in open(os.path.join(a.mined, "crops.jsonl"))]
kept = []
for s in range(0, len(rows), 256):
    chunk = rows[s:s + 256]
    ims = [cv2.imread(os.path.join(a.mined, r["file"])) for r in chunk]
    Q = wh(embed([imgArrayToRGBTensor(im) for im in ims] + [imgArrayToRGBTensor(cv2.rotate(im, cv2.ROTATE_180)) for im in ims]))
    S = Q @ Gw.T
    for j, r in enumerate(chunk):
        best = np.full(len(vocab), -np.inf, np.float32)
        np.maximum.at(best, inv, np.maximum(S[j], S[j + len(chunk)]))
        o = np.argsort(-best)[:2]
        if vocab[o[0]] == key(r["card"]):
            kept.append({"file": r["file"], "card": r["card"], "id": r["id"], "event": r["event"],
                         "sim": round(float(best[o[0]]), 3), "margin": round(float(best[o[0]] - best[o[1]]), 3)})
    if s % 5120 == 0:
        print(f"{s}/{len(rows)} kept {len(kept)}", flush=True)
with open(os.path.join(a.mined, "pseudo.jsonl"), "w") as fh:
    fh.writelines(json.dumps(r) + "\n" for r in kept)
print(f"kept {len(kept)} of {len(rows)} crops; {len({(r['id'], r['event']) for r in kept})} events, "
      f"{len({key(r['card']) for r in kept})} cards")
