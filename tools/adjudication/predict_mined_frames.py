#!/usr/bin/env python3
"""Predict a card for every crop mined by mine_frames.py, as the candidate set for adjudication.

Same role as the r7 `predict_unlabelled.py`, but for clock-sampled no-panel footage: those rows
carry no `event`/`card` field and there is no `pseudo.jsonl` of already-labelled crops to subtract.
Nothing written here is a label -- it is what the sheet adjudication judges, grouped by predicted
card so one reference comparison settles many crops.

Embeds in batches through `extract_arrays` and searches FAISS one batch at a time; the per-crop
path in the r7 script is ~10x slower and 287k crops makes that the difference between hours and a
day.

Usage:
  python3 tools/adjudication/predict_mined_frames.py <repo> <src_dir> <out.jsonl> [--limit N]
      [--batch 64] [--index PATH] [--meta PATH] [--ckpt PATH]

Defaults to the strongest registered stack: detector_obb_round2 crops (already cut by mine_frames)
scored by dino_index_b7 + dino_lora_r6.
"""
import argparse
import json
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("repo")
ap.add_argument("src", help="mine_frames.py --out dir (holds crops.jsonl + the jpgs)")
ap.add_argument("out", help="predictions jsonl; appended to, so the run resumes")
ap.add_argument("--limit", type=int, default=0, help="first N only (a biased slice: one video, early)")
ap.add_argument("--sample", type=int, default=0, help="N at random across the whole set; for probes")
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--topk", type=int, default=200, help="gallery neighbours fetched per crop")
ap.add_argument("--index", default="savedModels/dino_index_b7.faiss")
ap.add_argument("--meta", default="savedModels/dino_meta_b7.json")
ap.add_argument("--ckpt", default="savedModels/dino_lora_r6.pth")
a = ap.parse_args()

src = os.path.expanduser(a.src)
outp = os.path.expanduser(a.out)

sys.path.insert(0, a.repo)
os.chdir(a.repo)
import cv2
import numpy as np
from recognize import CardRecognizer, _card_shaped, _conf_signals

rows = [json.loads(l) for l in open(os.path.join(src, "crops.jsonl"))]
done = set()
if os.path.exists(outp):
    done = {json.loads(l)["file"] for l in open(outp) if l.strip()}
todo = [r for r in rows if r["file"] not in done]
if a.sample and a.sample < len(todo):
    import random
    todo = random.Random(0).sample(todo, a.sample)
elif a.limit:
    todo = todo[:a.limit]
print(f"{len(rows)} crops; already predicted {len(done)}; to do {len(todo)}", flush=True)
if not todo:
    sys.exit(0)

rec = CardRecognizer(yolo_path="savedModels/detector_obb_round2.pt",
                     index_path=a.index, meta_path=a.meta, lora_checkpoint=a.ckpt,
                     whiten=True, use_title_ocr=False, tta_copies=0)

# card_name per gallery row, pulled once; the per-crop dict lookup in the r7 script dominated its
# inner loop at k=200.
names = np.array([m["card_name"] for m in rec.meta])


def flush(batch, fh):
    imgs, keep, shapes = [], [], []
    for r in batch:
        im = cv2.imread(os.path.join(src, r["file"]))
        if im is None:
            continue
        imgs.append(im)
        keep.append(r)
        shapes.append(im.shape[:2])
    if not imgs:
        return 0
    vecs = np.asarray(rec.extractor.extract_arrays(imgs), dtype=np.float32)
    vecs = np.asarray(rec._whiten(vecs)).reshape(len(imgs), -1)
    sc, ix = rec._search(vecs, a.topk)
    sc, ix = np.asarray(sc), np.asarray(ix)
    for n, r in enumerate(keep):
        cand = names[ix[n]]
        # best score per distinct card name, order preserved (scores already descending)
        seen, top = {}, []
        for s, nm in zip(sc[n], cand):
            if nm not in seen:
                seen[nm] = float(s)
                top.append((nm, float(s)))
            if len(top) >= 10:
                break
        sig = _conf_signals([s for _, s in top])
        quad = np.float32(r["quad"]) if r.get("quad") else None
        h, w = shapes[n]
        fh.write(json.dumps({
            "file": r["file"], "id": r["id"], "t": r.get("t"),
            "pred": top[0][0], "pred2": top[1][0] if len(top) > 1 else None,
            "top5": [[nm, round(s, 4)] for nm, s in top[:5]],
            "sim": round(sig["sim"], 4), "margin": round(sig["margin"], 4),
            "gap_ratio": round(sig["gap_ratio"], 4), "softmax_p": round(sig["softmax_p"], 4),
            "gate": bool(sig["sim"] >= 0.40 or (sig["sim"] >= 0.25 and sig["gap_ratio"] >= 0.80)),
            "h": int(h), "w": int(w),
            "cardlike": bool(quad is None or _card_shaped(quad)),
            "quad": r.get("quad"),
        }) + "\n")
    return len(keep)


t0, n_done = time.time(), 0
with open(outp, "a") as fh:
    for i in range(0, len(todo), a.batch):
        n_done += flush(todo[i:i + a.batch], fh)
        if (i // a.batch) % 20 == 0:
            fh.flush()
            el = time.time() - t0
            rate = n_done / max(el, 1e-6)
            print(f"  {n_done}/{len(todo)}  {rate:.1f}/s  "
                  f"eta {(len(todo) - n_done) / max(rate, 1e-6) / 60:.0f} min", flush=True)
print(f"done {n_done} in {(time.time() - t0) / 60:.1f} min -> {outp}", flush=True)
