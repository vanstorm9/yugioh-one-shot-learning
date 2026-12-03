#!/usr/bin/env python3
"""
Precompute every gallery vector's k nearest gallery neighbours for recognize.py's
k-reciprocal re-ranking, so no gallery search runs at recognition time.

Output: <index>.nn<k>.npz with `ids` (N, k) and `kth` (N,) — the k-th score.
Neighbours come from CardRecognizer._search, the same search re-ranking runs
live, one query at a time (batching rounds differently and reorders ties).

Usage:  python build_rerank_table.py [--index savedModels/dino_index_lora.faiss] [--k 10]
"""
import argparse
import time

import numpy as np

import recognize

ap = argparse.ArgumentParser()
ap.add_argument("--index", default=recognize.INDEX_PATH)
ap.add_argument("--meta", default=recognize.META_PATH)
ap.add_argument("--k", type=int, default=10)
ap.add_argument("--whiten", action="store_true", help="table for the PCA-whitened gallery (--whiten)")
args = ap.parse_args()

rec = recognize.CardRecognizer(index_path=args.index, meta_path=args.meta,
                               rerank_k=0, use_title_ocr=False, whiten=args.whiten)
index = rec.index
n = index.ntotal
ids = np.empty((n, args.k), dtype=np.int64)
kth = np.empty(n, dtype=np.float32)
t0 = time.time()
for i in range(n):
    s, nn = rec._search(index.reconstruct(i).reshape(1, -1), args.k)
    ids[i], kth[i] = nn[0], s[0][-1]
    if i % 10000 == 0:
        print(f"  {i}/{n}  {time.time() - t0:.0f}s", flush=True)

out = f"{args.index}{'.whiten' if args.whiten else ''}.nn{args.k}.npz"
np.savez(out, ids=ids, kth=kth, gallery_sha256=recognize.gallery_sha256(index, rec.meta))
print(f"wrote {out} ({n} rows, {time.time() - t0:.0f}s)")
