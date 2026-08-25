#!/usr/bin/env python3
"""
Would "DINOv2 routes to a cluster, then a mini-classifier picks within it" work?

The design's ceiling is **routing accuracy**: whether the true card lands in the
same cluster as whatever stage 1 retrieves.  If routing is wrong, a per-cluster
specialist cannot recover — it will confidently pick the best member of the wrong
cluster, which is worse than today because the error arrives with more authority.

So this measures three things:

  1. Cluster structure over the clean database embeddings at several similarity
     thresholds — how many clusters, how big, how many cards are in one at all.
     This sizes the engineering cost (one model per cluster).
  2. Routing accuracy per eval set: is the truth in the top-1 card's cluster?
  3. Whether the confusions we actually observe are captured by clustering, or
     whether they cross cluster boundaries.

Usage:
  python test_cluster_routing.py
  python test_cluster_routing.py --thresholds 0.88 0.90 0.92
"""

import os
import sys
import json
import argparse
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
os.chdir(REPO)

ap = argparse.ArgumentParser()
ap.add_argument("--thresholds", type=float, nargs="+",
                default=[0.86, 0.88, 0.90, 0.92, 0.94])
ap.add_argument("--sets",  nargs="+", default=["eval_video", "eval_real"])
ap.add_argument("--index", default="savedModels/dino_index.faiss")
ap.add_argument("--meta",  default="savedModels/dino_meta.json")
args = ap.parse_args()

OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)


def load_vectors(index_path):
    cache = index_path + ".npy"
    if not (os.path.exists(cache)
            and os.path.getmtime(cache) >= os.path.getmtime(index_path)):
        import subprocess
        subprocess.run(
            [sys.executable, "-c",
             "import sys, numpy as np, faiss;"
             "idx = faiss.read_index(sys.argv[1]);"
             "np.save(sys.argv[2], idx.reconstruct_n(0, idx.ntotal))",
             index_path, cache], check=True)
    return np.load(cache, mmap_mode="r")


def base_of(folder):
    p = folder.split("-")
    while p and p[-1].isdigit():
        p.pop()
    return "-".join(p).lower()


VEC = load_vectors(args.index)
meta = json.load(open(args.meta))
names = [m["card_name"] for m in meta]
bases = np.array([base_of(n) for n in names])

# One CLEAN vector per card: the first row for each source image is the
# unaugmented copy, and we keep the first variant of each card.
seen_path, clean_rows = set(), []
for i, m in enumerate(meta):
    if m["abs_path"] in seen_path:
        continue
    seen_path.add(m["abs_path"])
    clean_rows.append(i)
clean_rows = np.array(clean_rows)
cb = bases[clean_rows]
_, first = np.unique(cb, return_index=True)
first = np.sort(first)
CARD_ROWS = clean_rows[first]
CARD_BASE = cb[first]
U = np.asarray(VEC[CARD_ROWS], dtype=np.float32)
idx_of = {b: i for i, b in enumerate(CARD_BASE)}
print(f"{len(CARD_BASE)} unique cards, one clean vector each\n")


# ---------------------------------------------------------------------------
# Clusters = connected components of the "similarity above threshold" graph.
# Single-linkage is the generous reading: it gives the design the largest
# possible clusters, hence the best possible routing accuracy.
# ---------------------------------------------------------------------------
def build_clusters(thresh, chunk=1024):
    parent = list(range(len(U)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for s in range(0, len(U), chunk):
        block = U[s:s + chunk] @ U.T                 # (chunk, N)
        for r in range(block.shape[0]):
            i = s + r
            block[r, i] = -1
            for j in np.where(block[r] >= thresh)[0]:
                union(i, int(j))
    lab = np.array([find(i) for i in range(len(U))])
    # relabel compactly
    remap = {v: k for k, v in enumerate(sorted(set(lab.tolist())))}
    return np.array([remap[v] for v in lab])


results = {}
print(f"{'thresh':>7} {'clusters':>9} {'in-cluster cards':>17} {'max size':>9} "
      f"{'mean size>1':>12} {'models needed':>14}")
print("-" * 76)
cluster_cache = {}
for th in args.thresholds:
    lab = build_clusters(th)
    cluster_cache[th] = lab
    sizes = Counter(lab.tolist())
    multi = {c: n for c, n in sizes.items() if n > 1}
    n_in = sum(multi.values())
    results[th] = {"n_clusters": len(sizes), "n_multi": len(multi),
                   "cards_in_multi": n_in,
                   "max_size": max(sizes.values()),
                   "mean_multi": float(np.mean(list(multi.values()))) if multi else 0.0}
    print(f"{th:>7.2f} {len(sizes):>9} {n_in:>10} ({100*n_in/len(U):>4.1f}%) "
          f"{max(sizes.values()):>9} "
          f"{results[th]['mean_multi']:>12.2f} {len(multi):>14}")

# ---------------------------------------------------------------------------
# Routing accuracy — the ceiling of the whole design
# ---------------------------------------------------------------------------
import cv2
from yugioh_utils import DINOv2Extractor
extractor = DINOv2Extractor()

queries = []
for s in args.sets:
    mp = os.path.join(s, "manifest.json")
    if not os.path.exists(mp):
        continue
    for m in json.load(open(mp)):
        gt = base_of(m["label"] + "-0-0")
        if gt not in idx_of:
            continue
        img = cv2.imread(os.path.join(s, "crops", m["file"]))
        if img is None:
            continue
        sims = np.asarray(VEC @ extractor.extract_array(img))
        order = np.argsort(-sims)
        top1 = None
        for i in order:
            top1 = bases[i]
            break
        queries.append({"set": s, "file": m["file"], "truth": gt, "top1": top1,
                        "top1_correct": top1 == gt})

print(f"\n{len(queries)} eval crops\n")
print("=== routing accuracy: is the truth in the top-1 card's cluster? ===")
print("(this is the ceiling for a per-cluster classifier; stage 1 top-1 is the floor)")
sets = sorted({q["set"] for q in queries})
hdr = f"{'thresh':>7} " + "".join(f"{s+' route':>18}" for s in sets)
print(hdr); print("-" * len(hdr))
route = {}
for th in args.thresholds:
    lab = cluster_cache[th]
    line = f"{th:>7.2f} "
    route[th] = {}
    for s in sets:
        sub = [q for q in queries if q["set"] == s]
        ok = sum(1 for q in sub
                 if lab[idx_of[q["top1"]]] == lab[idx_of[q["truth"]]])
        route[th][s] = 100 * ok / len(sub)
        line += f"{ok:>8}/{len(sub):<3}{100*ok/len(sub):>6.1f}%"
    print(line)

print(f"\n{'':>7} " + "".join(f"{s+' top1':>18}" for s in sets))
line = f"{'stage1':>7} "
for s in sets:
    sub = [q for q in queries if q["set"] == s]
    c = sum(q["top1_correct"] for q in sub)
    line += f"{c:>8}/{len(sub):<3}{100*c/len(sub):>6.1f}%"
print(line)

# ---------------------------------------------------------------------------
# Do the confusions we actually see live inside a cluster?
# ---------------------------------------------------------------------------
print("\n=== observed confusions vs cluster membership (thresh=0.90) ===")
lab90 = cluster_cache.get(0.90, cluster_cache[args.thresholds[0]])
print(f"{'truth':<34} {'stage-1 top1':<34} {'same cluster?':>13}")
print("-" * 84)
shown = 0
for q in queries:
    if q["top1_correct"]:
        continue
    same = lab90[idx_of[q["top1"]]] == lab90[idx_of[q["truth"]]]
    print(f"{q['truth']:<34} {q['top1']:<34} {'YES' if same else 'no':>13}")
    shown += 1
    if shown >= 16:
        break

json.dump({"clusters": {str(k): v for k, v in results.items()},
           "routing": {str(k): v for k, v in route.items()},
           "queries": queries},
          open(os.path.join(OUT, "cluster_routing.json"), "w"), indent=2)
print(f"\nwrote {os.path.join(OUT, 'cluster_routing.json')}")
