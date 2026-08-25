#!/usr/bin/env python3
"""
TEST 3 — The hybrid: retrieval narrows, OCR resolves, the gate abstains.

Test 2 showed that reranking with a DINOv2 embedding of the title strip does not
help — it even hurts slightly.  That is a statement about the *reader*, not the
information: the strips are plainly readable by eye, but a generic vision
embedding encodes texture and layout rather than glyph identity.

So this test swaps in an actual text reader (Tesseract) and matches the decoded
string against the candidate card names:

    final = alpha * whole_card_sim + (1 - alpha) * fuzzy_name_match

Then the Track-1 gate (sim AND margin) is applied on top, to see how the hybrid
behaves as a shippable configuration rather than just an accuracy number.

Usage:
  python test3_ocr_hybrid.py
  python test3_ocr_hybrid.py --ks 5 20 --alphas 1.0 0.6 0.4
"""

import os
import re
import sys
import json
import argparse
from difflib import SequenceMatcher

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_title as T

ap = argparse.ArgumentParser()
ap.add_argument("--ks",     type=int,   nargs="+", default=[3, 5, 10, 20, 50, 200])
ap.add_argument("--alphas", type=float, nargs="+",
                default=[1.0, 0.8, 0.6, 0.5, 0.4, 0.2, 0.0])
ap.add_argument("--sets",   nargs="+", default=["eval_video", "eval_real"])
args = ap.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

import pytesseract

VEC, names, bases, abs_paths = T.load_index_vectors()
from yugioh_utils import DINOv2Extractor
extractor = DINOv2Extractor()


def norm_text(s):
    """Uppercase, alphanumerics only — OCR punctuation is unreliable."""
    return re.sub(r"[^A-Z0-9]", "", s.upper())


def base_to_name(b):
    """arcana-knight-joker -> ARCANAKNIGHTJOKER (normalised for matching)"""
    return norm_text(b.replace("-", " "))


def ocr_strip(strip):
    """Read the name line. Upscaled because Tesseract likes ~30px glyph height."""
    g = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
    for psm in ("7", "6"):
        try:
            txt = pytesseract.image_to_string(g, config=f"--psm {psm}").strip()
        except Exception:
            txt = ""
        if norm_text(txt):
            return txt
    return ""


KMAX = max(args.ks)

# ---------------------------------------------------------------------------
# Stage 1 + OCR, once per crop
# ---------------------------------------------------------------------------
queries = []
for setname, fname, path, gt in T.load_eval(args.sets):
    bgr = cv2.imread(path)
    if bgr is None:
        continue
    sims = np.asarray(VEC @ extractor.extract_array(bgr))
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
    # retrieval margin for the Track-1 gate
    margin = cand[0][1] - (cand[1][1] if len(cand) > 1 else 0.0)

    card, info = T.rectify_card(bgr)
    strip = T.title_strip(card)
    txt = ocr_strip(strip)
    queries.append({
        "set": setname, "file": fname, "truth": gt, "cand": cand,
        "rect": info["method"], "ocr": txt, "ocr_norm": norm_text(txt),
        "strip_sharp": T.strip_sharpness(strip),
        "sim": cand[0][1], "margin": margin,
    })

print(f"{len(queries)} queries\n")

# ---------------------------------------------------------------------------
# How well did OCR read the name?
# ---------------------------------------------------------------------------
print("=== OCR quality vs the true card name ===")
print(f"{'set':<12} {'n':>4} {'got text':>9} {'exact':>7} {'ratio>=0.8':>11} {'mean ratio':>11}")
print("-" * 60)
for s in sorted({q["set"] for q in queries}):
    sub = [q for q in queries if q["set"] == s]
    got = [q for q in sub if q["ocr_norm"]]
    ratios = [SequenceMatcher(None, q["ocr_norm"], base_to_name(q["truth"])).ratio()
              for q in sub]
    ex = sum(1 for q in sub if q["ocr_norm"] == base_to_name(q["truth"]))
    hi = sum(1 for r in ratios if r >= 0.8)
    print(f"{s:<12} {len(sub):>4} {len(got):>9} {ex:>7} {hi:>11} {np.mean(ratios):>11.3f}")

print("\nsample decodes:")
for q in queries[:6] + queries[-6:]:
    print(f"  [{q['set']:<10}] {q['truth']:<34} rect={q['rect']:<12} "
          f"ocr={q['ocr']!r}")


def score(q, K, alpha):
    best, bs = None, -1e9
    for b, w in q["cand"][:K]:
        fz = SequenceMatcher(None, q["ocr_norm"], base_to_name(b)).ratio() \
            if q["ocr_norm"] else 0.0
        s = alpha * w + (1 - alpha) * fz
        if s > bs:
            bs, best = s, b
    return best


print("\n=== top-1 accuracy: K x alpha  (alpha=1.0 is the baseline control) ===")
for s in sorted({q["set"] for q in queries}):
    sub = [q for q in queries if q["set"] == s]
    print(f"\n--- {s}  (n={len(sub)}) ---")
    hdr = "  K    " + "".join(f"a={a:<6.2f}" for a in args.alphas)
    print(hdr); print("-" * len(hdr))
    for K in args.ks:
        line = f"  {K:<5}"
        for a in args.alphas:
            hit = sum(score(q, K, a) == q["truth"] for q in sub)
            line += f"{100*hit/len(sub):>6.1f}% "
        print(line)

# Overall grid + best
grid = {}
for K in args.ks:
    for a in args.alphas:
        hit = sum(score(q, K, a) == q["truth"] for q in queries)
        per = {}
        for s in sorted({q["set"] for q in queries}):
            sub = [q for q in queries if q["set"] == s]
            per[s] = round(100 * sum(score(q, K, a) == q["truth"] for q in sub) / len(sub), 1)
        grid[(K, a)] = (100 * hit / len(queries), per)

ctrl = grid[(args.ks[0], 1.0)][0]
bk = max(grid, key=lambda k: grid[k][0])
print(f"\n=== overall ===")
print(f"baseline (alpha=1.0):            {ctrl:.1f}%")
print(f"best hybrid (K={bk[0]}, alpha={bk[1]}): {grid[bk][0]:.1f}%   per-set {grid[bk][1]}")

# ---------------------------------------------------------------------------
# Conditioned on whether the title was actually readable
# ---------------------------------------------------------------------------
print("\n=== conditioned on OCR success ===")
K, a = bk
for tag, sel in [("OCR read something", [q for q in queries if q["ocr_norm"]]),
                 ("OCR read nothing",   [q for q in queries if not q["ocr_norm"]])]:
    if not sel:
        print(f"{tag:<22} none"); continue
    b1 = sum(score(q, K, 1.0) == q["truth"] for q in sel)
    bh = sum(score(q, K, a) == q["truth"] for q in sel)
    print(f"{tag:<22} n={len(sel):<3} baseline {100*b1/len(sel):>5.1f}%  "
          f"hybrid {100*bh/len(sel):>5.1f}%")

# ---------------------------------------------------------------------------
# With the Track-1 gate on top: precision / coverage of the shippable config
# ---------------------------------------------------------------------------
print("\n=== hybrid + Track-1 gate (sim>=0.70 AND margin>=0.027) ===")
print(f"{'config':<28} {'shown':>6} {'correct':>8} {'precision':>10} {'abstain':>8}")
print("-" * 64)
for tag, a2 in [("baseline alpha=1.0", 1.0), (f"hybrid alpha={a}", a)]:
    shown = [q for q in queries if q["sim"] >= 0.70 and q["margin"] >= 0.027]
    c = sum(score(q, K, a2) == q["truth"] for q in shown)
    prec = 100 * c / len(shown) if shown else float("nan")
    print(f"{tag:<28} {len(shown):>6} {c:>8} {prec:>9.1f}% "
          f"{100*(len(queries)-len(shown))/len(queries):>7.1f}%")

json.dump({"grid": {f"K{k}_a{aa}": v[0] for (k, aa), v in grid.items()},
           "queries": [{kk: vv for kk, vv in q.items() if kk != "cand"} for q in queries]},
          open(os.path.join(OUT, "test3_ocr_hybrid.json"), "w"), indent=2)
print(f"\nwrote {os.path.join(OUT, 'test3_ocr_hybrid.json')}")
