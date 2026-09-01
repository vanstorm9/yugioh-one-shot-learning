#!/usr/bin/env python3
"""
A colour encoder that understands the same colour brightened or darkened.

`test/colour-fusion/` showed colour is blur-robust but not capture-robust, and
that normalising illumination away is what makes it useful. The descriptors there
were chosen heuristically. This asks for the principled version: an encoder for
which "dark maroon" and "bright pink" are the same red, and which compares the
input card against the reference card rather than against an absolute scale.

THE MODEL. Brightening, darkening and white balance are, to a good
approximation, a per-channel gain (von Kries): C' = a_c * C. In log space that is
an additive per-channel offset. So two operations make an encoder blind to it:

  1. subtract the per-PIXEL mean across channels  -> removes intensity, leaving
     chromaticity, so a colour and a darker copy of it land in the same place
  2. subtract the per-CHANNEL mean across the region -> removes the illuminant
     offset a_c, so a warm-lit card matches a cool-lit one

That is `logchrom` below, and it is invariant to any diagonal illuminant times
any exposure by construction, not by tuning.

WHY THE PAIRWISE VERSION MOSTLY COLLAPSES. The natural reading of "compare the
input card's hue range against the reference card's" is to fit a colour transform
between the two and see what is left. But if that transform is a per-channel gain,
the least-squares fit is exactly d_c = mean(query_c) - mean(ref_c), so aligning
the pair gives the identical answer to normalising each side on its own. Adding a
per-channel scale makes it a z-score, which is again per-side. Any per-channel
affine alignment collapses into a static descriptor — no reference needed. And the
rank transform already covers every monotonic per-channel map, a strict superset
of affine.

The one alignment that does NOT collapse is one that MIXES channels: a full 3x3
matrix, which is what a non-diagonal white balance or sensor cross-talk looks
like. That genuinely needs the reference card, so it is tested as a rerank over
the top-K. It is also the risky one: 9 free parameters fitted to 36 grid points
can map fairly different palettes onto each other, which would raise the score of
every candidate and destroy discrimination. Measured here rather than assumed.

Descriptors:
  chroma      Lab a,b — best fixed descriptor from test/colour-fusion
  rank        per-channel rank transform — the previous best on blurry frames
  logchrom    von Kries invariant (above)
  huesat      saturation-weighted hue as (s*cos h, s*sin h); brightness dropped
  huehist     per-cell soft hue histogram, saturation-weighted — a cell's colour
              as a distribution over hues rather than an average, so two hues in
              one cell do not average into a third that is in neither

Usage:
  python test_shade_invariance.py
  python test_shade_invariance.py --rebuild
"""

import os
import sys
import json
import argparse
import subprocess

import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
os.chdir(REPO)

ap = argparse.ArgumentParser()
ap.add_argument("--index", default="savedModels/dino_index.faiss")
ap.add_argument("--meta",  default="savedModels/dino_meta.json")
ap.add_argument("--alphas", type=float, nargs="+",
                default=[1.0, 0.95, 0.9, 0.85, 0.8, 0.7, 0.5, 0.0])
ap.add_argument("--topk", type=int, default=50, help="candidates for the 3x3 rerank")
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--rebuild", action="store_true")
args = ap.parse_args()

OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

ART = (0.19, 0.68, 0.09, 0.91)
GRID = 6


def card_key(folder):
    p = folder.split("-")
    while p and p[-1].isdigit():
        p.pop()
    return "-".join(p).lower()


def load_index(index_path, meta_path):
    cache = index_path + ".npy"
    if not (os.path.exists(cache)
            and os.path.getmtime(cache) >= os.path.getmtime(index_path)):
        subprocess.run(
            [sys.executable, "-c",
             "import sys, numpy as np, faiss;"
             "i = faiss.read_index(sys.argv[1]);"
             "np.save(sys.argv[2], i.reconstruct_n(0, i.ntotal))",
             index_path, cache], check=True)
    vec = np.load(cache, mmap_mode="r")
    meta = json.load(open(meta_path))
    seen, rows = set(), []
    for i, m in enumerate(meta):
        if m["abs_path"] in seen:
            continue
        seen.add(m["abs_path"])
        rows.append(i)
    keys = np.array([card_key(meta[i]["card_name"]) for i in rows])
    _, first = np.unique(keys, return_index=True)
    first = np.sort(first)
    sel = [rows[i] for i in first]
    return (np.asarray(vec[sel], np.float32), keys[first],
            [meta[i]["abs_path"] for i in sel])


# ---------------------------------------------------------------------------
# Descriptors
# ---------------------------------------------------------------------------
def art_of(card):
    h, w = card.shape[:2]
    return card[int(ART[0] * h):int(ART[1] * h), int(ART[2] * w):int(ART[3] * w)]


def _unit(v):
    v = np.asarray(v, np.float32).ravel()
    v = v - v.mean()
    return (v / max(1e-9, float(np.linalg.norm(v)))).astype(np.float32)


def _grid(img, n=GRID):
    return cv2.resize(img, (n, n), interpolation=cv2.INTER_AREA)


def _rank_transform(ch):
    flat = ch.reshape(-1)
    order = np.argsort(flat, kind="stable")
    ranks = np.empty_like(order, dtype=np.float32)
    ranks[order] = np.arange(len(flat), dtype=np.float32)
    return (ranks / max(1.0, len(flat) - 1) * 255.0).reshape(ch.shape)


def desc_chroma(art):
    a = cv2.cvtColor(art, cv2.COLOR_BGR2LAB).astype(np.float32)
    return _unit(_grid(a[:, :, 1:]))


def desc_rank(art):
    a = cv2.cvtColor(art, cv2.COLOR_BGR2LAB).astype(np.float32)
    for c in range(3):
        a[:, :, c] = _rank_transform(a[:, :, c])
    return _unit(_grid(a))


def logchrom_map(art):
    """
    Per-pixel log-chromaticity with the region's illuminant offset removed.

    Step 1 (per-pixel channel mean) makes a colour and a darkened copy identical.
    Step 2 (per-channel region mean) cancels a diagonal illuminant.
    """
    f = np.log(art.astype(np.float32) + 1.0)
    f -= f.mean(axis=2, keepdims=True)          # intensity out
    f -= f.reshape(-1, 3).mean(axis=0)          # illuminant out
    return f


def desc_logchrom(art):
    return _unit(_grid(logchrom_map(art)))


def desc_huesat(art):
    """Hue as a vector on the colour circle, weighted by how colourful it is.

    Hue is already lightness-invariant, but it is meaningless for grey pixels, so
    weighting by saturation stops noise in dark or washed-out areas voting.
    """
    hsv = cv2.cvtColor(art, cv2.COLOR_BGR2HSV).astype(np.float32)
    th = hsv[:, :, 0] * (2.0 * np.pi / 180.0)
    s = hsv[:, :, 1] / 255.0
    return _unit(_grid(np.dstack([s * np.cos(th), s * np.sin(th)])))


HUE_BINS = 8


def desc_huehist(art, cells=3):
    """
    A cell's colour as a distribution over hues, not an average.

    Averaging hue over a cell containing red and blue yields a magenta that is in
    neither. Soft-binning keeps both, so a brightened red still votes into the
    red bin regardless of what shares its cell.
    """
    hsv = cv2.cvtColor(cv2.resize(art, (48, 48), interpolation=cv2.INTER_AREA),
                       cv2.COLOR_BGR2HSV).astype(np.float32)
    th = hsv[:, :, 0] * (HUE_BINS / 180.0)
    s = hsv[:, :, 1] / 255.0
    lo = np.floor(th).astype(int) % HUE_BINS
    frac = th - np.floor(th)
    h, w = th.shape
    ys = (np.arange(h) * cells // h)[:, None].repeat(w, 1)
    xs = (np.arange(w) * cells // w)[None, :].repeat(h, 0)
    out = np.zeros((cells, cells, HUE_BINS), np.float32)
    for weight, bins in ((1.0 - frac, lo), (frac, (lo + 1) % HUE_BINS)):
        np.add.at(out, (ys, xs, bins), s * weight)
    return _unit(np.sqrt(out))


DESCS = {"chroma": desc_chroma, "rank": desc_rank, "logchrom": desc_logchrom,
         "huesat": desc_huesat, "huehist": desc_huehist}

print("loading index...", flush=True)
U, KEYS, PATHS = load_index(args.index, args.meta)
print(f"  {len(KEYS)} cards")

# ---------------------------------------------------------------------------
# Sanity check: are these encoders actually shade-invariant?
# ---------------------------------------------------------------------------
print("\n=== invariance check: same card, re-lit ===")
probe = cv2.resize(cv2.imread(PATHS[0]), (500, 730))
pa = art_of(probe)


def relight(art, gains, gamma=1.0):
    f = art.astype(np.float32) / 255.0
    f = np.clip(f ** gamma, 0, 1)
    f = f * np.asarray(gains, np.float32)[None, None, :]
    return np.clip(f * 255.0, 0, 255).astype(np.uint8)


CASES = [
    ("darkened x0.5",        relight(pa, (0.5, 0.5, 0.5))),
    ("brightened x1.6",      relight(pa, (1.6, 1.6, 1.6))),
    ("warm white balance",   relight(pa, (0.75, 1.0, 1.3))),
    ("cool white balance",   relight(pa, (1.3, 1.0, 0.75))),
    ("gamma 0.6 (lifted)",   relight(pa, (1.0, 1.0, 1.0), gamma=0.6)),
]
print(f"{'descriptor':<10} " + "".join(f"{n.split()[0][:9]:>11}" for n, _ in CASES) + f"{'WORST':>9}")
print("-" * (10 + 11 * len(CASES) + 9))
for k, fn in DESCS.items():
    ref = fn(pa)
    sims = [float(ref @ fn(v)) for _, v in CASES]
    print(f"{k:<10} " + "".join(f"{s:>11.4f}" for s in sims) + f"{min(sims):>9.4f}")
print("1.0000 = perfectly blind to that change. Note gamma is NOT a per-channel")
print("gain, so logchrom is not expected to be exactly invariant to it.")

# ---------------------------------------------------------------------------
# Database side
# ---------------------------------------------------------------------------
CACHE = os.path.join(OUT, "shade_db.npz")
if os.path.exists(CACHE) and not args.rebuild:
    z = np.load(CACHE)
    DB = {k: z[k] for k in DESCS}
    GRIDS = z["grids"]
    print("\ncolour database loaded from cache")
else:
    print(f"\nbuilding colour database over {len(PATHS)} cards...", flush=True)
    DB = {k: [] for k in DESCS}
    GRIDS = []
    for n, p in enumerate(PATHS):
        im = cv2.imread(p)
        card = cv2.resize(im, (500, 730)) if im is not None \
            else np.zeros((730, 500, 3), np.uint8)
        art = art_of(card)
        for k, fn in DESCS.items():
            DB[k].append(fn(art))
        # raw log grid, for the 3x3 alignment that cannot be precomputed
        GRIDS.append(_grid(np.log(art.astype(np.float32) + 1.0)).reshape(-1, 3))
        if (n + 1) % 3000 == 0:
            print(f"  {n+1}/{len(PATHS)}", flush=True)
    DB = {k: np.stack(v) for k, v in DB.items()}
    GRIDS = np.stack(GRIDS).astype(np.float32)
    np.savez_compressed(CACHE, grids=GRIDS, **DB)
    print(f"wrote {CACHE}")

from yugioh_utils import DINOv2Extractor
ex = DINOv2Extractor(lora_checkpoint=None)

# ---------------------------------------------------------------------------
# Real photographs
# ---------------------------------------------------------------------------
rows = []
for s in ("eval_real", "eval_video"):
    mp = os.path.join(s, "manifest.json")
    if not os.path.exists(mp):
        continue
    got = 0
    for m in json.load(open(mp)):
        crop = cv2.imread(os.path.join(s, "crops", m["file"]))
        if crop is None:
            continue
        t = np.where(KEYS == card_key(m["label"] + "-0-0"))[0]
        if not len(t):
            continue
        card = cv2.resize(crop, (500, 730))
        art = art_of(card)
        rows.append((int(t[0]), ex.extract_array(card),
                     {k: fn(art) for k, fn in DESCS.items()},
                     _grid(np.log(art.astype(np.float32) + 1.0)).reshape(-1, 3), s))
        got += 1
    print(f"{s}: {got} crops")

n = len(rows)
SETS = ["eval_real", "eval_video"]
NS = {s: sum(1 for r in rows if r[4] == s) for s in SETS}


def report(title, scorer):
    h = {s: 0 for s in SETS}
    for r in rows:
        h[r[4]] += int(scorer(r) == r[0])
    tot = sum(h.values())
    print(f"{title:<34} " + "".join(f"{100*h[s]/max(1,NS[s]):>13.1f}%" for s in SETS)
          + f"{100*tot/n:>10.1f}%")
    return tot


hdr = f"{'':<34} " + "".join(f"{s:>14}" for s in SETS) + f"{'overall':>11}"
print(f"\n=== descriptor ALONE, real photographs vs {len(KEYS)} cards ===")
print(hdr)
print("-" * len(hdr))
report("DINOv2", lambda r: int(np.argmax(U @ r[1])))
for k in DESCS:
    report(k, lambda r, k=k: int(np.argmax(DB[k] @ r[2][k])))

print(f"\n=== fused: alpha * dino + (1-alpha) * colour ===")
best = {}
for k in DESCS:
    print(f"\n  {k}")
    print(hdr)
    for a in args.alphas:
        tot = report(f"  alpha {a:.2f}",
                     lambda r, k=k, a=a: int(np.argmax(
                         a * (U @ r[1]) + (1 - a) * (DB[k] @ r[2][k]))))
        if best.get(k, (None, -1))[1] < tot:
            best[k] = (a, tot)

# ---------------------------------------------------------------------------
# The one genuinely pairwise comparison: full 3x3 alignment on the top-K
# ---------------------------------------------------------------------------
def align_rerank(r, k, alpha, penalty):
    """Fit a 3x3 colour matrix from candidate to query, score the residual."""
    base = alpha * (U @ r[1]) + (1 - alpha) * (DB[k] @ r[2][k])
    cand = np.argpartition(-base, args.topk)[:args.topk]
    Q = r[3] - r[3].mean(0)                        # query grid, log space
    qn = max(1e-6, float(np.linalg.norm(Q)))
    out = []
    for c in cand:
        C = GRIDS[c] - GRIDS[c].mean(0)
        A, *_ = np.linalg.lstsq(C, Q, rcond=None)  # C @ A ~= Q
        resid = float(np.linalg.norm(C @ A - Q)) / qn
        # how far the fitted transform is from a plain gain (diagonal)
        off = float(np.linalg.norm(A - np.diag(np.diag(A))))
        out.append(-resid - penalty * off)
    return int(cand[int(np.argmax(out))])


print(f"\n=== 3x3 pairwise alignment, reranking top-{args.topk} ===")
print("Only a channel-MIXING transform needs the reference card; per-channel")
print("gain or affine alignment reduces to the static descriptors above.")
print(hdr)
print("-" * len(hdr))
bk, (ba, _) = max(best.items(), key=lambda kv: kv[1][1])
report(f"baseline: {bk} alpha {ba:.2f}",
       lambda r: int(np.argmax(ba * (U @ r[1]) + (1 - ba) * (DB[bk] @ r[2][bk]))))
for pen in (0.0, 0.5, 2.0):
    report(f"  + 3x3 align, penalty {pen}",
           lambda r, pen=pen: align_rerank(r, bk, ba, pen))

print(f"\n=== best fixed fusion per descriptor (of {n} crops) ===")
print(f"{'descriptor':<11} {'alpha':>7} {'correct':>9} {'overall':>9}")
print("-" * 40)
base = sum(int(np.argmax(U @ r[1])) == r[0] for r in rows)
print(f"{'DINO only':<11} {1.0:>7.2f} {base:>9} {100*base/n:>8.1f}%")
for k, (a, tot) in sorted(best.items(), key=lambda kv: -kv[1][1]):
    print(f"{k:<11} {a:>7.2f} {tot:>9} {100*tot/n:>8.1f}%")

# ---------------------------------------------------------------------------
# Held-out alpha, so the winner is not just the best-fitted one
# ---------------------------------------------------------------------------
print(f"\n=== {args.folds}-fold CV: alpha chosen on the other folds ===")
rng = np.random.default_rng(0)
folds = np.array_split(rng.permutation(n), args.folds)
ALPHAS = [a for a in args.alphas if a > 0]
print(f"{'descriptor':<11} {'held-out DINO':>15} {'held-out fused':>16} {'delta':>10}")
print("-" * 55)
for k in DESCS:
    bh = fh = 0
    for f, te in enumerate(folds):
        tr = np.concatenate([folds[j] for j in range(args.folds) if j != f])

        def score(idxs, a):
            return sum(int(np.argmax(a * (U @ rows[i][1])
                                     + (1 - a) * (DB[k] @ rows[i][2][k]))) == rows[i][0]
                       for i in idxs)
        a_star = max(ALPHAS, key=lambda a: score(tr, a))
        bh += score(te, 1.0)
        fh += score(te, a_star)
    print(f"{k:<11} {f'{bh}/{n} = {100*bh/n:.1f}%':>15} "
          f"{f'{fh}/{n} = {100*fh/n:.1f}%':>16} "
          f"{f'{100*(fh-bh)/n:+.1f}pp':>10}")

print(f"\nn={n}, one crop is {100/n:.1f}pp. Trust the CV column.")
