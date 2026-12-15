#!/usr/bin/env python3
"""
Tier-1 prototype: temporal aggregation over a video track vs. per-frame retrieval.

A card is visible across many consecutive frames; motion blur is uncorrelated
frame-to-frame, so pooling a rolling window of per-frame embeddings should beat
any single blurry frame. This mirrors the set-/template-based recognition
literature (NAN 1603.05474, GhostVLAD 1810.09951, QAN 1704.03373): collapse a
set of frames of one identity into one embedding, optionally weighting each
frame by a quality score.

Quality signal here is the crop's Laplacian variance (sharpness) — the only
quality proxy this model exposes cheaply (the extractor L2-normalises
internally, so MagFace-style feature-norm quality is unavailable).

Pooling schemes compared, per rolling window of W frames:
  single   : embed only the sharpest frame in the window (max Laplacian var)
  topk     : mean of the K sharpest frames' embeddings
  mean     : equal mean of all W frames' embeddings
  qmean    : sharpness-weighted mean (weight ∝ Laplacian variance)
W=1 reduces every scheme to the per-frame baseline.

Reported over windows whose ground-truth card is in the index, per embedding
(base = frozen DINOv2, lora = LoRA/ArcFace), so the comparison is apples-to-apples.
"""
import os, sys, json, subprocess, argparse
from collections import defaultdict
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--sets", nargs="+", default=["eval_video_blur", "eval_video"])
ap.add_argument("--base-index", default="savedModels/dino_index_base.faiss")
ap.add_argument("--base-meta",  default="savedModels/dino_meta_base.json")
ap.add_argument("--lora-index", default="savedModels/dino_index_lora.faiss")
ap.add_argument("--lora-meta",  default="savedModels/dino_meta_lora.json")
ap.add_argument("--lora-ckpt",  default="savedModels/dino_lora_holdout.pth")
ap.add_argument("--window", type=int, nargs="+", default=[1, 3, 5, 9],
                help="Rolling window size(s) in frames. W=1 is the per-frame baseline.")
ap.add_argument("--stride", type=int, default=1, help="Rolling window stride.")
ap.add_argument("--topk", type=int, default=3, help="K for the 'topk sharpest' scheme.")
args = ap.parse_args()


def load_vectors(index_path):
    cache = index_path + ".npy"
    if not (os.path.exists(cache)
            and os.path.getmtime(cache) >= os.path.getmtime(index_path)):
        print(f"exporting {index_path} -> {cache} (subprocess)...", flush=True)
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


VEC = {"base": load_vectors(args.base_index), "lora": load_vectors(args.lora_index)}
names = {"base": [m["card_name"] for m in json.load(open(args.base_meta))],
         "lora": [m["card_name"] for m in json.load(open(args.lora_meta))]}
INV, VOCAB, PRESENT = {}, {}, {}
for e in ("base", "lora"):
    assert len(names[e]) == VEC[e].shape[0]
    bases = [base_name(n) for n in names[e]]
    vocab = sorted(set(bases))
    vidx = {b: i for i, b in enumerate(vocab)}
    INV[e] = np.array([vidx[b] for b in bases])
    VOCAB[e] = vocab
    PRESENT[e] = set(bases)

# torch only after the npy export (faiss/torch OpenMP segfaults otherwise)
import cv2
from yugioh_utils import DINOv2Extractor
EXT = {"base": DINOv2Extractor(lora_checkpoint=None),
       "lora": DINOv2Extractor(lora_checkpoint=args.lora_ckpt)}


def card_scores(sims, inv, nvocab):
    best = np.full(nvocab, -np.inf, dtype=np.float32)
    np.maximum.at(best, inv, sims.astype(np.float32))
    return best


def topN(scores, vocab, n):
    idx = np.argpartition(-scores, n)[:n]
    return [vocab[i] for i in idx[np.argsort(-scores[idx])]]


def pooled_vecs(emb, blur, k):
    """Return {scheme: unit vector} for one window. emb:(W,768) unit rows, blur:(W,)."""
    order = np.argsort(-blur)                       # sharpest first
    single = emb[order[0]]
    top = emb[order[:k]].mean(axis=0)
    mean = emb.mean(axis=0)
    w = np.clip(blur, 1e-6, None)
    qmean = (emb * (w / w.sum())[:, None]).sum(axis=0)
    out = {}
    for name, v in (("single", single), ("topk", top), ("mean", mean), ("qmean", qmean)):
        out[name] = v / (np.linalg.norm(v) + 1e-12)
    return out


SCHEMES = ("single", "topk", "mean", "qmean")


def eval_set(setdir, W, stride, k):
    manifest = json.load(open(os.path.join(setdir, "manifest.json")))
    crops = os.path.join(setdir, "crops")
    # Group crops into tracks, ordered by frame. Keyed by (label, track) where the
    # set carries a track id: the same card appears in several unrelated placements
    # (eval_youtube_wcs has Mulcharmy-Fuwalos as track 13 and again as track 44,
    # ~23 min apart), and pooling across them averages two different card instances.
    tracks = defaultdict(list)
    for m in manifest:
        tracks[(m["label"], m.get("track"))].append(m)
    # per-crop embeddings + sharpness, cached per file
    emb_cache = {}
    blur_cache = {}
    for m in manifest:
        img = cv2.imread(os.path.join(crops, m["file"]))
        blur_cache[m["file"]] = cv2.Laplacian(
            cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        emb_cache[m["file"]] = {e: EXT[e].extract_array(img) for e in ("base", "lora")}

    tally = {e: {s: {"t1": 0, "t5": 0} for s in SCHEMES} for e in ("base", "lora")}
    n = {"base": 0, "lora": 0}
    for (label, _track), ms in tracks.items():
        gt = base_name(label + "-0-0")
        ms = sorted(ms, key=lambda x: x["frame"])
        for start in range(0, max(1, len(ms) - W + 1), stride):
            win = ms[start:start + W]
            if len(win) < W:
                break
            blur = np.array([blur_cache[m["file"]] for m in win])
            for e in ("base", "lora"):
                if gt not in PRESENT[e]:
                    continue
                emb = np.stack([emb_cache[m["file"]][e] for m in win])
                pv = pooled_vecs(emb, blur, k)
                if SCHEMES[0] == "single":  # count each window once per embedding
                    n[e] += 1
                for s in SCHEMES:
                    sc = card_scores(VEC[e] @ pv[s], INV[e], len(VOCAB[e]))
                    top5 = topN(sc, VOCAB[e], 5)
                    tally[e][s]["t1"] += top5[0] == gt
                    tally[e][s]["t5"] += gt in top5
    return n, tally


for W in args.window:
    print(f"\n================  window W={W}  stride={args.stride}  topk={args.topk}  ================")
    agg = {e: {s: {"t1": 0, "t5": 0} for s in SCHEMES} for e in ("base", "lora")}
    agg_n = {"base": 0, "lora": 0}
    for s_dir in args.sets:
        if not os.path.isdir(s_dir):
            continue
        n, tally = eval_set(s_dir, W, args.stride, args.topk)
        for e in ("base", "lora"):
            if not n[e]:
                continue
            print(f"\n{s_dir}  [{e}]  ({n[e]} windows)")
            print(f"  {'scheme':<8} {'top1':>12} {'top5':>12}")
            for s in SCHEMES:
                t1, t5 = tally[e][s]["t1"], tally[e][s]["t5"]
                print(f"  {s:<8} {t1:>3}/{n[e]} {100*t1/n[e]:>5.1f}% "
                      f"{t5:>3}/{n[e]} {100*t5/n[e]:>5.1f}%")
                agg[e][s]["t1"] += t1; agg[e][s]["t5"] += t5
            agg_n[e] += n[e]
    print(f"\nOVERALL W={W}")
    for e in ("base", "lora"):
        if not agg_n[e]:
            continue
        print(f"  [{e}]  ({agg_n[e]} windows)")
        print(f"  {'scheme':<8} {'top1':>12} {'top5':>12}")
        for s in SCHEMES:
            t1, t5 = agg[e][s]["t1"], agg[e][s]["t5"]
            print(f"  {s:<8} {t1:>3}/{agg_n[e]} {100*t1/agg_n[e]:>5.1f}% "
                  f"{t5:>3}/{agg_n[e]} {100*t5/agg_n[e]:>5.1f}%")
