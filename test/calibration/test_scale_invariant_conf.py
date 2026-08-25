#!/usr/bin/env python3
"""
Make the confidence gate portable across embeddings.

The problem: `sim >= 0.70 AND margin >= 0.027` was tuned on the frozen DINOv2
embedding and does not transfer.  ArcFace crushes similarities toward 1.0 —
correct answers sit at sim 0.996 / margin 0.0074 versus base's 0.908 / 0.0779 —
so the sim arm becomes a no-op, the margin arm rejects nearly everything, and the
`0.8*sim + 0.2*ratio` OCR blend inverts because `sim` is almost constant.

Every downstream constant is implicitly tied to one embedding's scale.  This test
looks for confidence signals that are scale-FREE by construction, so a single
threshold works for both embeddings:

  gap_ratio  (s1-s2)/(s1-sK)   numerator and denominator both scale with the
                               embedding's spread, so the ratio is invariant
  margin_z   (s1-s2)/std(s2..sK)   margin in units of the local noise
  softmax_p  softmax(s/T)[0], T=std(s2..sK)   probability-like, spread-normalised
  sim, margin                  the current absolute signals, as the control

It also re-tests the OCR blend using candidate similarities normalised WITHIN the
list (snorm = (s-sK)/(s1-sK)) so that `alpha` means the same thing in both
embedding spaces.

Success criterion: one (signal, threshold) pair that holds ~100% precision on
BOTH embeddings while showing at least as many cards as the current base-tuned
gate (36/52).

Usage:
  python test_scale_invariant_conf.py
"""

import os
import sys
import json
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
os.chdir(REPO)

ap = argparse.ArgumentParser()
ap.add_argument("--topk", type=int, default=20, help="candidate list depth")
args = ap.parse_args()

OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

import cv2
import title_ocr
from recognize import CardRecognizer, _card_key

ARMS = {
    "base": dict(index="savedModels/dino_index.faiss",
                 meta="savedModels/dino_meta.json", lora=None),
    "lora": dict(index="savedModels/dino_index_lora.faiss",
                 meta="savedModels/dino_meta_lora.json",
                 lora="savedModels/dino_lora_holdout.pth"),
}


def conf_signals(s):
    """s: descending candidate similarities (one per distinct card)."""
    s = np.asarray(s, float)
    s1 = s[0]
    s2 = s[1] if len(s) > 1 else 0.0
    sK = s[-1]
    spread = max(1e-9, s1 - sK)
    tail = s[1:] if len(s) > 1 else np.array([0.0])
    sd = max(1e-9, float(tail.std()))
    z = (s - s1) / sd
    p = np.exp(z - z.max())
    p = p / p.sum()
    return {
        "sim":       float(s1),
        "margin":    float(s1 - s2),
        "gap_ratio": float((s1 - s2) / spread),
        "margin_z":  float((s1 - s2) / sd),
        "softmax_p": float(p[0]),
    }


def collect(cfg):
    rec = CardRecognizer(index_path=cfg["index"], meta_path=cfg["meta"],
                         lora_checkpoint=cfg["lora"], top_k=5)
    rows = []
    for setname in ("eval_video", "eval_real"):
        for m in json.load(open(f"{setname}/manifest.json")):
            gt = _card_key(m["label"] + "-0-0")
            crop = cv2.imread(f"{setname}/crops/{m['file']}")
            emb = rec.extractor.extract_array(crop)
            sims, idxs = rec.index.search(emb.reshape(1, -1).astype("float32"), 400)
            cand, seen = [], set()
            for j, i in enumerate(idxs[0]):
                nm = rec.meta[i]["card_name"]
                k = _card_key(nm)
                if k in seen:
                    continue
                seen.add(k)
                cand.append((nm, k, float(sims[0][j])))
                if len(cand) >= args.topk:
                    break
            sig = conf_signals([c[2] for c in cand])

            info = title_ocr.identify(crop, [c[0] for c in cand])
            ratios = [0.0] * len(cand)
            if info["index"] >= 0:
                _, _, ratios = title_ocr.match_candidates(
                    info["text"], [c[0] for c in cand])

            # Blend on similarities normalised WITHIN the candidate list so that
            # alpha carries the same meaning in both embedding spaces.
            s = np.array([c[2] for c in cand])
            snorm = (s - s[-1]) / max(1e-9, s[0] - s[-1])

            rows.append({
                "set": setname, "file": m["file"], "truth": gt,
                "stage1": cand[0][1],
                "keys": [c[1] for c in cand],
                "snorm": snorm.tolist(), "ratios": list(ratios),
                "ocr_ratio": info["ratio"], **sig,
            })
    return rows


data = {a: collect(cfg) for a, cfg in ARMS.items()}
json.dump(data, open(os.path.join(OUT, "calibration_raw.json"), "w"))


def auc(scores, labels):
    scores = np.asarray(scores, float)
    labels = np.asarray(labels, bool)
    if labels.all() or not labels.any():
        return float("nan")
    u, inv, cnt = np.unique(scores, return_inverse=True, return_counts=True)
    order = np.argsort(scores)
    rk = np.empty(len(scores), float)
    rk[order] = np.arange(1, len(scores) + 1)
    sm = np.zeros(len(u))
    np.add.at(sm, inv, rk)
    rk = (sm / cnt)[inv]
    npos = labels.sum()
    return float((rk[labels].sum() - npos * (npos + 1) / 2) / (npos * (~labels).sum()))


SIGNALS = ["sim", "margin", "gap_ratio", "margin_z", "softmax_p"]

print("=== how well does each signal predict a correct stage-1 answer? ===")
print(f"{'signal':<11} " + "".join(f"{a+' AUC':>12}" for a in ARMS)
      + f"{'AUC gap':>10}")
print("-" * 46)
for sg in SIGNALS:
    aucs = {}
    for a in ARMS:
        lb = [r["stage1"] == r["truth"] for r in data[a]]
        aucs[a] = auc([r[sg] for r in data[a]], lb)
    print(f"{sg:<11} " + "".join(f"{aucs[a]:>12.3f}" for a in ARMS)
          + f"{abs(aucs['base']-aucs['lora']):>10.3f}")

print("\n=== value ranges (why absolute thresholds do not transfer) ===")
print(f"{'signal':<11} " + "".join(f"{a+' median':>14}" for a in ARMS))
print("-" * 40)
for sg in SIGNALS:
    print(f"{sg:<11} " + "".join(
        f"{np.median([r[sg] for r in data[a]]):>14.4f}" for a in ARMS))


def rerank(r, alpha, use_norm=True):
    base = r["snorm"] if use_norm else None
    best, bs = r["keys"][0], -1e9
    for i, k in enumerate(r["keys"]):
        s = (alpha * (base[i] if use_norm else 0.0)
             + (1 - alpha) * r["ratios"][i])
        if s > bs:
            bs, best = s, k
    return best


print("\n=== OCR blend on within-list normalised similarity ===")
print(f"{'alpha':>6} " + "".join(f"{a+' top1':>12}" for a in ARMS))
print("-" * 32)
best_alpha = None
for alpha in [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.2, 0.0]:
    accs = {}
    for a in ARMS:
        accs[a] = 100 * np.mean([rerank(r, alpha) == r["truth"] for r in data[a]])
    print(f"{alpha:>6.1f} " + "".join(f"{accs[a]:>11.1f}%" for a in ARMS))
    score = min(accs.values())
    if best_alpha is None or score > best_alpha[1]:
        best_alpha = (alpha, score, dict(accs))
print(f"  -> best worst-case alpha = {best_alpha[0]} ({best_alpha[2]})")

ALPHA = best_alpha[0]

print("\n=== single portable gate: one threshold, both embeddings ===")
print("(precision/coverage after OCR rerank, gate = signal >= t OR ocr_ratio >= 0.80)")
results = {}
for sg in SIGNALS:
    lo = min(min(r[sg] for r in data[a]) for a in ARMS)
    hi = max(max(r[sg] for r in data[a]) for a in ARMS)
    best = None
    for t in np.linspace(lo, hi, 400):
        ok = True
        cov = {}
        for a in ARMS:
            sel = [r for r in data[a]
                   if r[sg] >= t or r["ocr_ratio"] >= 0.80]
            if not sel:
                ok = False
                break
            corr = sum(rerank(r, ALPHA) == r["truth"] for r in sel)
            if corr != len(sel):
                ok = False
                break
            cov[a] = len(sel)
        if ok and (best is None or min(cov.values()) > min(best[1].values())):
            best = (t, cov)
    results[sg] = best
    if best:
        t, cov = best
        print(f"  {sg:<11} t={t:<9.4f} " + "  ".join(
            f"{a}: {cov[a]}/{len(data[a])} ({100*cov[a]/len(data[a]):.0f}%)"
            for a in ARMS))
    else:
        print(f"  {sg:<11} no single threshold reaches 100% precision on both")

usable = {k: v for k, v in results.items() if v}
if usable:
    winner = max(usable, key=lambda k: min(usable[k][1].values()))
    t, cov = usable[winner]
    print(f"\nWINNER: {winner} >= {t:.4f}  with OCR alpha={ALPHA}")
    for a in ARMS:
        print(f"  {a}: shows {cov[a]}/{len(data[a])} "
              f"({100*cov[a]/len(data[a]):.0f}%), abstain "
              f"{100*(len(data[a])-cov[a])/len(data[a]):.1f}%")
    print("\nBaseline for comparison: the base-tuned absolute gate "
          "(sim>=0.70 AND margin>=0.027) showed 36/52 on base and 24/52 on lora.")
    json.dump({"signal": winner, "threshold": float(t), "alpha": ALPHA,
               "coverage": cov},
              open(os.path.join(OUT, "calibration_chosen.json"), "w"), indent=2)
else:
    print("\nNo portable signal found at 100% precision.")
