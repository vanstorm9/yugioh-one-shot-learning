#!/usr/bin/env python3
"""
Prototype: fuse frozen-base and LoRA/ArcFace retrieval, measure on the eval sets.

The two embeddings live in different-scaled cosine spaces (base spreads over
~[0.1, 0.9], ArcFace compresses into ~[0.95, 0.99]), so score-level fusion is
dominated by LoRA. Reciprocal Rank Fusion combines the two *rankings* instead,
which is scale-free: a card ranked high by either embedding is surfaced.

    RRF(card) = sum_space  1 / (K + rank_space(card))

Reported over the crops whose ground-truth card is in BOTH indexes, so base,
LoRA and fusion share one denominator.
"""
import os, sys, json, subprocess, argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--sets", nargs="+", default=["eval_video", "eval_real"])
ap.add_argument("--base-index", default="savedModels/dino_index_base.faiss")
ap.add_argument("--base-meta",  default="savedModels/dino_meta_base.json")
ap.add_argument("--lora-index", default="savedModels/dino_index_lora.faiss")
ap.add_argument("--lora-meta",  default="savedModels/dino_meta_lora.json")
ap.add_argument("--lora-ckpt",  default="savedModels/dino_lora_holdout.pth")
ap.add_argument("--rrf-k", type=int, nargs="+", default=[60])
ap.add_argument("--sharp", type=float, nargs="+", default=[40, 55, 70],
                help="Adaptive fusion: include base in RRF only when the crop's "
                     "Laplacian variance >= this. Base collapses to noise under "
                     "motion blur (its top-1 similarity stays high while wrong, "
                     "so blur is the reliable gate, not base confidence).")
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


VEC_B = load_vectors(args.base_index)
VEC_L = load_vectors(args.lora_index)
names_B = [m["card_name"] for m in json.load(open(args.base_meta))]
names_L = [m["card_name"] for m in json.load(open(args.lora_meta))]
assert len(names_B) == VEC_B.shape[0] and len(names_L) == VEC_L.shape[0]

bases_B = [base_name(n) for n in names_B]
bases_L = [base_name(n) for n in names_L]
vocab = sorted(set(bases_B) | set(bases_L))
vidx = {b: i for i, b in enumerate(vocab)}
inv_B = np.array([vidx[b] for b in bases_B])
inv_L = np.array([vidx[b] for b in bases_L])
in_both = set(bases_B) & set(bases_L)

# torch only after the npy export
import cv2
from yugioh_utils import DINOv2Extractor
ext_B = DINOv2Extractor(lora_checkpoint=None)
ext_L = DINOv2Extractor(lora_checkpoint=args.lora_ckpt)


def card_scores(sims, inv):
    """Best row-similarity collapsed to one score per vocab card (-inf if absent)."""
    best = np.full(len(vocab), -np.inf, dtype=np.float32)
    np.maximum.at(best, inv, sims.astype(np.float32))
    return best


def ranks_from(scores):
    """0-based rank per vocab card (rank 0 = best)."""
    order = np.argsort(-scores)
    r = np.empty(len(scores), dtype=np.int32)
    r[order] = np.arange(len(scores))
    return r


def topN(scores, n):
    idx = np.argpartition(-scores, n)[:n]
    return [vocab[i] for i in idx[np.argsort(-scores[idx])]]


def eval_set(setdir, K, sharp):
    manifest = json.load(open(os.path.join(setdir, "manifest.json")))
    crops = os.path.join(setdir, "crops")
    methods = ("base", "lora", "rrf", "adaptive")
    tally = {m: {"t1": 0, "t5": 0} for m in methods}
    n = 0
    n_base_used = 0
    fusion_rescues = []
    for m in manifest:
        gt = base_name(m["label"] + "-0-0")
        if gt not in in_both:
            continue
        n += 1
        crop = cv2.imread(os.path.join(crops, m["file"]))
        sB = card_scores(VEC_B @ ext_B.extract_array(crop), inv_B)
        sL = card_scores(VEC_L @ ext_L.extract_array(crop), inv_L)
        rB, rL = ranks_from(sB), ranks_from(sL)
        rrf = 1.0 / (K + rB) + 1.0 / (K + rL)
        # Adaptive: fuse base only on sharp crops. Base collapses under motion
        # blur while staying confidently wrong, so gate on crop sharpness
        # (Laplacian variance), not base similarity.
        blur = cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY),
                             cv2.CV_64F).var()
        use_base = blur >= sharp
        n_base_used += use_base
        adaptive = rrf if use_base else 1.0 / (K + rL)
        for name, sc in (("base", sB), ("lora", sL), ("rrf", rrf), ("adaptive", adaptive)):
            top5 = topN(sc, 5)
            tally[name]["t1"] += top5[0] == gt
            tally[name]["t5"] += gt in top5
        # did adaptive fusion recover a card LoRA-alone missed at top-1?
        if topN(adaptive, 1)[0] == gt and topN(sL, 1)[0] != gt:
            fusion_rescues.append((m["label"], int(rL[vidx[gt]]), int(rB[vidx[gt]])))
    return n, tally, fusion_rescues, n_base_used


methods = ("base", "lora", "rrf", "adaptive")
for K in args.rrf_k:
    for sharp in args.sharp:
        print(f"\n================  RRF K={K}   adaptive sharp>={sharp}  ================")
        agg = {m: {"t1": 0, "t5": 0} for m in methods}
        agg_n = agg_base_used = 0
        for s in args.sets:
            if not os.path.isdir(s):
                continue
            n, tally, rescues, n_base_used = eval_set(s, K, sharp)
            agg_n += n; agg_base_used += n_base_used
            print(f"\n{s}  ({n} crops; base used by adaptive on {n_base_used})")
            print(f"  {'method':<9} {'top1':>12} {'top5':>12}")
            for name in methods:
                t1, t5 = tally[name]["t1"], tally[name]["t5"]
                print(f"  {name:<9} {t1:>3}/{n} {100*t1/n:>5.1f}% {t5:>3}/{n} {100*t5/n:>5.1f}%")
                agg[name]["t1"] += t1; agg[name]["t5"] += t5
            if rescues:
                print(f"  adaptive top-1 rescues (card, lora_rank, base_rank):")
                for c, rl, rb in rescues:
                    print(f"     {c:<34} lora#{rl:<6} base#{rb}")
        print(f"\nOVERALL ({agg_n} crops; base used on {agg_base_used})")
        print(f"  {'method':<9} {'top1':>12} {'top5':>12}")
        for name in methods:
            t1, t5 = agg[name]["t1"], agg[name]["t5"]
            print(f"  {name:<9} {t1:>3}/{agg_n} {100*t1/agg_n:>5.1f}% {t5:>3}/{agg_n} {100*t5/agg_n:>5.1f}%")
