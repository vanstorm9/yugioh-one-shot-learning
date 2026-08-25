#!/usr/bin/env python3
"""
TEST 2 — Does a title-strip reranker actually improve top-1 accuracy?

Stage 1 is the existing whole-card DINOv2 retrieval, which gives a candidate
list.  Stage 2 re-scores those candidates using ONLY the high-resolution title
strip, then the two scores are blended:

    final = alpha * whole_card_sim + (1 - alpha) * title_sim

Sweeping alpha and K shows whether the title carries independent signal.
alpha=1.0 reproduces the baseline exactly, which is the control.

A reranker is bounded by recall@K (measured separately: eval_real 100% at K=3,
eval_video 16% at K=5 rising to 100% only at K=400), so K is swept too.

Usage:
  python test2_title_rerank.py
  python test2_title_rerank.py --ks 5 20 50 --alphas 1.0 0.7 0.5
"""

import os
import sys
import json
import argparse

import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_title as T

ap = argparse.ArgumentParser()
ap.add_argument("--ks",     type=int,   nargs="+", default=[3, 5, 10, 20, 50])
ap.add_argument("--alphas", type=float, nargs="+",
                default=[1.0, 0.9, 0.8, 0.7, 0.5, 0.3, 0.0])
ap.add_argument("--sets",   nargs="+", default=["eval_video", "eval_real"])
args = ap.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

VEC, names, bases, abs_paths = T.load_index_vectors()
from yugioh_utils import DINOv2Extractor
extractor = DINOv2Extractor()
from yugioh_utils import _dino_transform
from PIL import Image

dbf = T.db_folders()
KMAX = max(args.ks)


@torch.no_grad()
def embed_bgr_batch(bgrs, bs=32):
    """Embed BGR images with the same pooling the index uses."""
    outs = []
    for i in range(0, len(bgrs), bs):
        pils = [Image.fromarray(cv2.cvtColor(b, cv2.COLOR_BGR2RGB))
                for b in bgrs[i:i + bs]]
        t = torch.cat([_dino_transform(p).unsqueeze(0) for p in pils]).to(extractor.device)
        h = extractor.model(pixel_values=t).last_hidden_state
        outs.append(extractor._pool(h).cpu().numpy())
    return np.concatenate(outs, 0)


_strip_cache = {}


def db_strip_emb(card_base):
    """Title-strip embedding for a database card (cached)."""
    if card_base in _strip_cache:
        return _strip_cache[card_base]
    paths = dbf.get(card_base)
    if not paths:
        _strip_cache[card_base] = None
        return None
    im = cv2.imread(paths[0])
    if im is None:
        _strip_cache[card_base] = None
        return None
    card, _ = T.rectify_card(im)
    e = embed_bgr_batch([T.prep_strip_for_dino(T.title_strip(card))])[0]
    _strip_cache[card_base] = e
    return e


# ---------------------------------------------------------------------------
# Stage 1 once per crop, then rerank
# ---------------------------------------------------------------------------
queries = []
for setname, fname, path, gt in T.load_eval(args.sets):
    bgr = cv2.imread(path)
    if bgr is None:
        continue
    emb = extractor.extract_array(bgr)
    sims = np.asarray(VEC @ emb)

    # collapse index rows to distinct cards, best score per card
    order = np.argsort(-sims)[:KMAX * 25]
    cand, seen = [], set()
    for i in order:
        b = bases[i]
        if b in seen:
            continue
        seen.add(b)
        cand.append((b, float(sims[i])))
        if len(cand) >= KMAX:
            break

    card, info = T.rectify_card(bgr)
    strip = T.title_strip(card)
    q_strip_emb = embed_bgr_batch([T.prep_strip_for_dino(strip)])[0]

    queries.append({
        "set": setname, "file": fname, "truth": gt,
        "cand": cand, "rect": info["method"],
        "strip_sharp": T.strip_sharpness(strip),
        "q_strip": q_strip_emb,
    })
    print(f"  stage1 {setname}/{fname}", flush=True)

print(f"\n{len(queries)} queries prepared\n")

# Pre-embed all database strips we will need
need = {b for q in queries for b, _ in q["cand"][:KMAX]}
print(f"embedding {len(need)} candidate title strips...", flush=True)
for i, b in enumerate(sorted(need)):
    db_strip_emb(b)
print("done\n")


def run(K, alpha):
    per_set = {}
    for q in queries:
        cand = q["cand"][:K]
        best, best_s = None, -1e9
        for b, wsim in cand:
            de = db_strip_emb(b)
            tsim = float(np.dot(q["q_strip"], de)) if de is not None else 0.0
            s = alpha * wsim + (1 - alpha) * tsim
            if s > best_s:
                best_s, best = s, b
        d = per_set.setdefault(q["set"], {"n": 0, "hit": 0})
        d["n"] += 1
        d["hit"] += best == q["truth"]
    return per_set


print("=== top-1 accuracy: K x alpha  (alpha=1.0 is the baseline control) ===")
sets = sorted({q["set"] for q in queries})
for s in sets:
    print(f"\n--- {s} ---")
    hdr = "  K   " + "".join(f"a={a:<6.2f}" for a in args.alphas)
    print(hdr)
    print("-" * len(hdr))
    for K in args.ks:
        line = f"  {K:<4}"
        for a in args.alphas:
            r = run(K, a)[s]
            line += f"{100*r['hit']/r['n']:>6.1f}% "
        print(line)

# Best configuration overall, and whether it beats the control
grid = {}
for K in args.ks:
    for a in args.alphas:
        r = run(K, a)
        tot_n = sum(v["n"] for v in r.values())
        tot_h = sum(v["hit"] for v in r.values())
        grid[(K, a)] = (100 * tot_h / tot_n, {s: 100 * r[s]["hit"] / r[s]["n"] for s in r})

ctrl = grid[(args.ks[0], 1.0)][0]
best_key = max(grid, key=lambda k: grid[k][0])
print(f"\n=== overall ===")
print(f"baseline (alpha=1.0)      : {ctrl:.1f}%")
print(f"best (K={best_key[0]}, alpha={best_key[1]}): {grid[best_key][0]:.1f}%  "
      f"per-set {({k: round(v,1) for k,v in grid[best_key][1].items()})}")

# Does the title help where titles are legible?
print("\n=== conditioned on title-strip sharpness ===")
med = np.median([q["strip_sharp"] for q in queries])
for tag, sel in [("legible (lap >= 100)", [q for q in queries if q["strip_sharp"] >= 100]),
                 ("unreadable (lap < 20)", [q for q in queries if q["strip_sharp"] < 20])]:
    if not sel:
        print(f"{tag}: none")
        continue
    for a in (1.0, 0.7):
        hit = 0
        for q in sel:
            cand = q["cand"][:20]
            best, bs = None, -1e9
            for b, w in cand:
                de = db_strip_emb(b)
                ts = float(np.dot(q["q_strip"], de)) if de is not None else 0.0
                sc = a * w + (1 - a) * ts
                if sc > bs:
                    bs, best = sc, b
            hit += best == q["truth"]
        print(f"{tag:<24} alpha={a}: {hit}/{len(sel)} = {100*hit/len(sel):.1f}%")

json.dump({f"K{k}_a{a}": grid[(k, a)][0] for k, a in grid},
          open(os.path.join(OUT, "test2_grid.json"), "w"), indent=2)
print(f"\nwrote {os.path.join(OUT, 'test2_grid.json')}")
