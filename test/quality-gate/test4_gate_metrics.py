#!/usr/bin/env python3
"""
TEST 4 — Precision, recall, ROC and accuracy for a given checkpoint + index.

test1 asks whether a gate signal exists at all and test2 sweeps one degradation at a
time; both run the frozen backbone. This asks what the shipped gate delivers for one
(checkpoint, index) pair, so two fine-tunes can be compared on the numbers a user feels:

  accuracy    P(top-1 correct)                 -- retrieval quality, gate off
  precision   P(correct | gate accepted)       -- how often an emitted label is right
  recall      P(gate accepted | correct)       -- how much correct work the gate keeps
  end-to-end  P(accepted and correct)          -- fraction of crops that get a right label
  ROC AUC     ranking power of each signal for predicting a correct top-1

Substrate is the labelled eval crops plus every level of test2's degradation ladders,
pooled. The undegraded sets are ~100% correct and so contain no negatives at all;
degrading crops that start out correct is what produces wrong predictions whose ground
truth is still trustworthy. Tournament footage is NOT scored here -- its crops carry a
per-event label rather than a per-crop one, so eval_broadcast_events.py scores it at the
event level instead.

The checkpoint and the index must be the same embedding -- an index built by a different
encoder scores near chance, which looks like a training regression and is not one.

  python test4_gate_metrics.py --ckpt savedModels/dino_lora_broadcast_r3.pth \
      --index savedModels/dino_index_b4.faiss --meta savedModels/dino_meta_b4.json --whiten
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default=None, help="LoRA checkpoint; omit for the frozen backbone")
ap.add_argument("--index", default=C.INDEX)
ap.add_argument("--meta", default=C.META)
ap.add_argument("--whiten", action="store_true", help="PCA-whiten, as live.sh does")
ap.add_argument("--sets", nargs="+", default=["eval_video", "eval_real"],
                help="Sets of pre-cut crops. eval_real_world holds whole photos, not "
                     "crops, so it is scored by eval_real_world.py instead.")
ap.add_argument("--tag", default="")
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                              "results", "test4_gate_metrics.jsonl"))
a = ap.parse_args()

os.makedirs(os.path.dirname(a.out), exist_ok=True)

loaded = C.load_index(a.index, a.meta, whiten=a.whiten)
vec, names, bases = loaded[0], loaded[1], loaded[2]
wh = loaded[3] if a.whiten else None
index_bases = set(bases.tolist())

print(f"index: {vec.shape[0]} vectors, {len(index_bases)} cards, whiten={a.whiten}")
print(f"ckpt:  {a.ckpt or 'frozen dinov2'}")

import cv2
extractor = C.get_extractor(a.ckpt)

# Only crops that are correct undegraded can degrade INTO being wrong, which is the
# transition the ROC is fitted over.
pool, rows = [], []
for setname, fname, path, gt in C.load_eval_crops(tuple(a.sets)):
    if gt not in index_bases:
        continue
    bgr = cv2.imread(path)
    if bgr is None:
        continue
    sig, pred, ok, _ = C.evaluate_crop(bgr, gt, vec, bases, extractor, wh=wh)
    if ok:
        pool.append((setname, fname, bgr, gt))
    sig.update(set=setname, file=fname, truth=gt, pred=pred, correct=bool(ok),
               deg="none", level=0.0)
    rows.append(sig)
n_clean = len(rows)
print(f"crops: {n_clean} labelled, {len(pool)} correct undegraded\n")

for dname, dfn, levels in C.LADDERS:
    for lv in levels:
        degraded = [dfn(bgr, lv) for _, _, bgr, _ in pool]
        # Level 0 of each ladder is the identity, already counted as the clean pass.
        if all(np.array_equal(d, bgr) for d, (_, _, bgr, _) in zip(degraded, pool)):
            continue
        for d, (setname, fname, _, gt) in zip(degraded, pool):
            sig, pred, ok, _ = C.evaluate_crop(d, gt, vec, bases, extractor, wh=wh)
            sig.update(set=setname, file=fname, truth=gt, pred=pred, correct=bool(ok),
                       deg=dname, level=float(lv))
            rows.append(sig)
    print(f"  {dname} done ({len(rows)} rows)", flush=True)

labels = np.array([r["correct"] for r in rows])
print(f"\n=== accuracy, gate off ===")
print(f"  {'clean crops':<22} {labels[:n_clean].sum():>5}/{n_clean:<6} "
      f"{100*labels[:n_clean].mean():>5.1f}%")
for d in sorted({r["deg"] for r in rows} - {"none"}):
    m = np.array([r["deg"] == d for r in rows])
    print(f"  {'degraded: ' + d:<22} {labels[m].sum():>5}/{m.sum():<6} {100*labels[m].mean():>5.1f}%")
print(f"  {'POOLED':<22} {labels.sum():>5}/{len(rows):<6} {100*labels.mean():>5.1f}%")

SIGNALS = ["sim", "margin", "margin_rel", "gap_ratio", "margin_z", "softmax_p",
           "lap", "lap_norm", "ten", "area", "minside", "brightness", "contrast"]
print("\n=== ROC AUC for predicting a correct top-1 (pooled) ===")
aucs = {}
for s in SIGNALS:
    v = [r[s] for r in rows]
    aucs[s] = C.auc(v, labels)
    print(f"  {s:<12} {aucs[s]:>6.3f}   correct={np.mean([x for x, l in zip(v, labels) if l]):>11.3f}"
          f"  wrong={np.mean([x for x, l in zip(v, labels) if not l]):>11.3f}")


def gate_scores(conds_list):
    """Accepted mask for an OR of conjunctions, as recognize.py applies them."""
    acc = np.zeros(len(rows), bool)
    for conds in conds_list:
        if not conds:
            continue
        ok = np.ones(len(rows), bool)
        for c in conds:
            ok &= np.array([r.get(c["signal"], 0.0) >= c["threshold"] for r in rows])
        acc |= ok
    return acc


def report(acc, label):
    tp = int((acc & labels).sum())
    fp = int((acc & ~labels).sum())
    fn = int((~acc & labels).sum())
    tn = int((~acc & ~labels).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec and rec and prec + rec else float("nan")
    print(f"  {label:<30} precision {100*prec:>5.1f}%  recall {100*rec:>5.1f}%  "
          f"F1 {100*f1:>5.1f}%  gate-acc {100*(tp+tn)/len(rows):>5.1f}%  "
          f"end-to-end {100*tp/len(rows):>5.1f}%  (accepted {tp+fp})")
    return {"label": label, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": prec, "recall": rec, "f1": f1,
            "gate_accuracy": (tp + tn) / len(rows), "end_to_end": tp / len(rows)}


# The sidecar recognize.py would load for this index, so the headline row is the
# operating point production actually runs rather than a threshold chosen here.
side = a.index + (".whiten" if a.whiten else "") + ".calib.json"
calib = json.load(open(side)) if os.path.exists(side) else None
print(f"\n=== shipped operating point ({side if calib else 'no sidecar -- recognize.py defaults'}) ===")
if calib:
    shipped = report(gate_scores([calib.get("conditions"), calib.get("alt_conditions")]),
                     "shipped calibration")
else:
    shipped = report(gate_scores([[{"signal": "sim", "threshold": 0.70},
                                   {"signal": "margin", "threshold": 0.027}]]), "DEFAULT_CALIB")

best = max((s for s in ["sim", "margin", "gap_ratio", "softmax_p"] if not np.isnan(aucs[s])),
           key=lambda s: aucs[s])
print(f"\n=== threshold sweep on the best-AUC retrieval signal: {best} (AUC {aucs[best]:.3f}) ===")
sweep = []
for t in np.quantile([r[best] for r in rows], np.linspace(0.05, 0.95, 10)):
    sweep.append(report(gate_scores([[{"signal": best, "threshold": float(t)}]]),
                        f"{best} >= {t:.4f}"))

rec = {"ckpt": a.ckpt, "index": a.index, "meta": a.meta, "whiten": a.whiten, "tag": a.tag,
       "n_rows": len(rows), "n_clean": n_clean,
       "accuracy_clean": float(labels[:n_clean].mean()),
       "accuracy_pooled": float(labels.mean()),
       "auc": {k: (None if np.isnan(v) else round(v, 4)) for k, v in aucs.items()},
       "shipped": shipped, "sweep": sweep}
with open(a.out, "a") as f:
    f.write(json.dumps(rec) + "\n")
print(f"\nappended to {a.out}")
