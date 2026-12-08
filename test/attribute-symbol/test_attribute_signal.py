#!/usr/bin/env python3
"""
Is the attribute disc (top-right circle) worth encoding as a colour signal?

Two questions, because they have different answers:

  1. HOW MUCH is it worth if read perfectly?  Pure information theory over the
     14,521-card database -- attribute is a low-cardinality label, so there is a
     hard ceiling on what it can buy no matter how well it is read.
  2. CAN it be read at all in the regime that needs help?  The disc is 0.9% of
     the card by area. DINOv2 sees it as ~15x29 px of a 224px input, and
     eval_video sits at blur 67, below the sharpness ~100 where the CRNN title
     recogniser already dies. Measured as 7-way attribute accuracy from disc
     colour: clean, under a blur/white-balance/exposure sweep, and on the 52
     real eval crops.

Usage:
  python test_attribute_signal.py                # everything
  python test_attribute_signal.py --info-only    # question 1 only
  python test_attribute_signal.py --per-attr 400
"""

import os
import re
import sys
import json
import glob
import math
import argparse
import collections

import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
os.chdir(REPO)
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)

CARDINFO = "https://db.ygoprodeck.com/api/v7/cardinfo.php"
CARDINFO_CACHE = os.path.join(RESULTS, "cardinfo.json")

# The attribute disc, as a fraction of a rectified full card.  Verified against
# cardDatabaseFull scans (813x1185): y 0.045-0.115, x 0.815-0.945 -> 83x106 px,
# 0.91% of the card area.
DISC = (0.045, 0.115, 0.815, 0.945)

ATTRS = ["DARK", "LIGHT", "EARTH", "WATER", "FIRE", "WIND"]  # DIVINE: 6 cards, dropped

ap = argparse.ArgumentParser()
ap.add_argument("--info-only", action="store_true")
ap.add_argument("--per-attr", type=int, default=400)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
rng = np.random.default_rng(args.seed)


def sanitize(name):
    """download_dataset.py's folder convention."""
    name = re.sub(r"[^a-zA-Z0-9 ]", "", name)
    return re.sub(r" +", " ", name).strip().replace(" ", "-")


def cardinfo():
    if not os.path.exists(CARDINFO_CACHE):
        import urllib.request
        print("fetching cardinfo.php ...")
        urllib.request.urlretrieve(CARDINFO, CARDINFO_CACHE)
    return json.load(open(CARDINFO_CACHE))["data"]


# ---------------------------------------------------------------------------
# 1. The ceiling: how much can a perfectly-read attribute buy?
# ---------------------------------------------------------------------------
def effective_classes(counter):
    """
    1 / sum(p^2).  This is the honest version of "how many bins is it": the
    expected fraction of the database surviving an exact-match filter is
    sum(p^2), because both the query and the distractors are drawn from the same
    skewed distribution.  Raw entropy flatters a skewed label.
    """
    n = sum(counter.values())
    ps = [v / n for v in counter.values()]
    surviving = sum(p * p for p in ps)
    H = -sum(p * math.log2(p) for p in ps if p > 0)
    return n, H, surviving, 1.0 / surviving


def information_ceiling(cards):
    print("=" * 72)
    print("1. CEILING -- what a perfectly-read label is worth")
    print("=" * 72)
    n = len(cards)
    print(f"\n{n} cards, so naming one costs log2(N) = {math.log2(n):.2f} bits.\n")

    fields = {
        "attribute":  collections.Counter(str(c.get("attribute", "(none)")) for c in cards),
        "frameType":  collections.Counter(str(c.get("frameType")) for c in cards),
    }
    joint = collections.Counter(
        (str(c.get("frameType")), str(c.get("attribute", "(none)"))) for c in cards)
    fields["frame x attribute"] = joint

    print(f"{'label':22s} {'H':>6s} {'survive':>8s} {'eff.bins':>9s} {'usable bits':>12s} {'share of 13.83':>15s}")
    for name, c in fields.items():
        _, H, surv, eff = effective_classes(c)
        bits = math.log2(eff)
        print(f"{name:22s} {H:6.2f} {surv:8.1%} {eff:9.2f} {bits:12.2f} {bits/math.log2(n):15.0%}")

    print("\nattribute breakdown:")
    ca = fields["attribute"]
    for k, v in ca.most_common():
        print(f"   {k:10s} {v:6d} {v/n:6.1%}")

    # What does attribute add ON TOP of the frame colour, which is a far larger,
    # higher-contrast region and is already partly visible to the colour path?
    _, _, s_frame, _ = effective_classes(fields["frameType"])
    _, _, s_joint, _ = effective_classes(joint)
    print(f"\nframe alone leaves {s_frame:.1%} of the database; frame+attribute leaves "
          f"{s_joint:.1%}.")
    print(f"attribute's marginal contribution on top of frame: "
          f"{math.log2(s_frame/s_joint):.2f} bits "
          f"({s_frame/s_joint:.2f}x extra pruning).")
    return {k: effective_classes(v) for k, v in fields.items()}


# ---------------------------------------------------------------------------
# 2. Can it be read?  Disc-colour features.
# ---------------------------------------------------------------------------
def disc_region(card):
    h, w = card.shape[:2]
    return card[int(DISC[0] * h):int(DISC[1] * h), int(DISC[2] * w):int(DISC[3] * w)]


def disc_feature(card):
    """
    Colour of the disc, deliberately shape-blind -- the whole premise is that the
    glyph is unreadable when blurred but the base hue survives.

    rg-chromaticity (intensity cancels) on a 3x3 grid, plus the median of the
    Lab chroma axes.  Median rather than mean because the white/black kanji and
    the "DARK"/"WATER" caption occupy a large share of the disc and drag a mean
    toward neutral.
    """
    d = disc_region(card)
    if d.size == 0 or min(d.shape[:2]) < 3:
        return None
    a = d.astype(np.float32) + 1.0
    chroma = (a / a.sum(axis=2, keepdims=True))[:, :, :2]
    grid = cv2.resize(chroma, (3, 3), interpolation=cv2.INTER_AREA).ravel()
    lab = cv2.cvtColor(d, cv2.COLOR_BGR2LAB)
    med = np.median(lab[:, :, 1:].reshape(-1, 2), axis=0) / 255.0
    return np.concatenate([grid * 3.0, med]).astype(np.float32)


def degrade(card, sigma=0.0, wb=None, gain=1.0, jpeg=None):
    """Capture degradations, in the order a camera applies them."""
    x = card.astype(np.float32)
    if wb is not None:
        x = x * np.array(wb, np.float32)[None, None, :]
    x = np.clip(x * gain, 0, 255).astype(np.uint8)
    if sigma > 0:
        k = int(2 * round(3 * sigma) + 1)
        x = cv2.GaussianBlur(x, (k, k), sigma)
    if jpeg is not None:
        # 4:2:0 chroma subsampling is cv2's default and is the point of the test:
        # it halves chroma resolution, which costs a 0.9%-area target much more
        # than it costs the artwork.
        ok, buf = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, jpeg])
        x = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return x


def build_database(cards):
    """Sample cards per attribute and extract disc features from local scans."""
    by_code = {}
    for c in cards:
        at = str(c.get("attribute", ""))
        if at not in ATTRS:
            continue
        for img in c.get("card_images", []):
            by_code[str(img["id"])] = at
        by_code[str(c["id"])] = at

    folders = collections.defaultdict(list)
    for path in glob.glob("cardDatabaseFull/*"):
        code = os.path.basename(path).split("-")[-1]
        at = by_code.get(code)
        if at:
            folders[at].append(path)

    X, y, paths = [], [], []
    for at in ATTRS:
        pool = sorted(folders[at])
        take = pool if len(pool) <= args.per_attr else [
            pool[i] for i in rng.choice(len(pool), args.per_attr, replace=False)]
        for folder in take:
            jpgs = glob.glob(os.path.join(folder, "*.jpg"))
            if not jpgs:
                continue
            img = cv2.imread(jpgs[0])
            if img is None:
                continue
            f = disc_feature(img)
            if f is None:
                continue
            X.append(f)
            y.append(ATTRS.index(at))
            paths.append(jpgs[0])
        print(f"   {at:6s} {len([1 for v in y if v == ATTRS.index(at)]):4d} scans "
              f"(of {len(pool)} in db)")
    return np.array(X, np.float32), np.array(y), paths


class NearestCentroid:
    """Deliberately the weakest possible reader: if the hue signal is there, a
    centroid finds it; if a centroid cannot, the signal is not clean hue."""

    def fit(self, X, y):
        self.C = np.stack([X[y == k].mean(axis=0) for k in range(len(ATTRS))])
        return self

    def predict(self, X):
        d = ((X[:, None, :] - self.C[None, :, :]) ** 2).sum(axis=2)
        return d.argmin(axis=1)


def readability(cards):
    print("\n" + "=" * 72)
    print("2. READABILITY -- can the disc colour be recovered?")
    print("=" * 72)
    print("\nsampling database scans:")
    X, y, paths = build_database(cards)
    print(f"\n{len(X)} cards, {X.shape[1]}-float disc descriptor")

    idx = rng.permutation(len(X))
    cut = int(0.7 * len(X))
    tr, te = idx[:cut], idx[cut:]
    clf = NearestCentroid().fit(X[tr], y[tr])
    clean = (clf.predict(X[te]) == y[te]).mean()
    prior = max(collections.Counter(y[te].tolist()).values()) / len(te)
    print(f"\nclean held-out 7-way accuracy: {clean:.1%}  (majority-class prior {prior:.1%})")

    # Confusions on clean data: which attributes are hue-adjacent?
    cm = np.zeros((len(ATTRS), len(ATTRS)), int)
    for t, p in zip(y[te], clf.predict(X[te])):
        cm[t, p] += 1
    print("\nclean confusion (rows = truth):")
    print("        " + " ".join(f"{a[:4]:>5s}" for a in ATTRS))
    for i, a in enumerate(ATTRS):
        print(f"  {a[:6]:6s} " + " ".join(f"{v:5d}" for v in cm[i]))

    # Degradation sweep on the held-out scans.  Centroids stay fitted on clean
    # data: that is the deployment situation -- the index is built from clean
    # scans and the query is a photograph.
    print("\ndegradation sweep (centroids fitted on CLEAN scans):")
    print(f"  {'condition':44s} {'acc':>7s}")
    conds = [
        ("clean", dict()),
        ("blur sigma 1", dict(sigma=1)),
        ("blur sigma 2", dict(sigma=2)),
        ("blur sigma 4", dict(sigma=4)),
        ("blur sigma 8", dict(sigma=8)),
        ("warm white balance (1.15R/0.9B)", dict(wb=(0.90, 1.0, 1.15))),
        ("cool white balance (0.9R/1.15B)", dict(wb=(1.15, 1.0, 0.90))),
        ("underexposed x0.6", dict(gain=0.6)),
        ("overexposed x1.6 (clips)", dict(gain=1.6)),
        ("jpeg q40 (4:2:0 chroma)", dict(jpeg=40)),
        ("video-like: blur 4 + warm wb + q40", dict(sigma=4, wb=(0.90, 1.0, 1.15), jpeg=40)),
        ("video-like + underexposed", dict(sigma=4, wb=(0.90, 1.0, 1.15), gain=0.6, jpeg=40)),
    ]
    sweep = {}
    te_paths = [paths[i] for i in te]
    te_y = y[te]
    imgs = [cv2.imread(p) for p in te_paths]
    for label, kw in conds:
        Xd, yd = [], []
        for img, t in zip(imgs, te_y):
            if img is None:
                continue
            f = disc_feature(degrade(img, **kw))
            if f is None:
                continue
            Xd.append(f)
            yd.append(t)
        acc = (clf.predict(np.array(Xd, np.float32)) == np.array(yd)).mean()
        sweep[label] = float(acc)
        print(f"  {label:44s} {acc:7.1%}")

    # A misread disc is worse than no disc if used as a hard filter, so record
    # the break-even read accuracy for the pruning it buys.
    return clean, sweep, clf, X, y


def on_real_crops(cards, clf):
    """
    The disc on the actual eval crops.  These are axis-aligned YOLO boxes, not
    perspective-rectified cards, so this measures colour AND localisation
    together -- which is the honest test, because a 0.9%-area target is far less
    forgiving of a sloppy crop than the 34%-area art window is.
    """
    print("\n" + "=" * 72)
    print("3. THE 52 REAL CROPS")
    print("=" * 72)
    attr_of = {}
    for c in cards:
        attr_of[sanitize(c["name"]).lower()] = str(c.get("attribute", "(none)"))

    out = {}
    for name, mpath, cdir in [("eval_real", "eval_real/manifest.json", "eval_real/crops"),
                              ("eval_video", "eval_video/manifest.json", "eval_video/crops")]:
        rows = json.load(open(mpath))
        n = ok = skipped = 0
        details = []
        for r in rows:
            truth = attr_of.get(r["label"].lower())
            if truth not in ATTRS:
                skipped += 1
                continue
            img = cv2.imread(os.path.join(cdir, r["file"]))
            if img is None:
                skipped += 1
                continue
            f = disc_feature(img)
            if f is None:
                skipped += 1
                continue
            pred = ATTRS[int(clf.predict(f[None, :])[0])]
            n += 1
            ok += (pred == truth)
            details.append(dict(file=r["file"], blur=r.get("blur"), truth=truth, pred=pred))
        acc = ok / n if n else float("nan")
        print(f"\n{name}: {ok}/{n} attributes read correctly ({acc:.1%}), "
              f"{skipped} skipped (spell/trap or unmapped)")
        for d in details:
            mark = "ok  " if d["truth"] == d["pred"] else "MISS"
            print(f"   {mark} {d['file']:28s} blur {d['blur']:9.1f}  "
                  f"{d['truth']:6s} -> {d['pred']}")
        out[name] = dict(correct=ok, n=n, acc=acc, details=details)
    return out


def break_even(surviving_frac):
    """
    A hard attribute prefilter with read accuracy q: with probability (1-q) it
    deletes the true card outright.  It only helps when the true card was
    outranked by distractors that the filter removes.  Even generously assuming
    the filter fixes EVERY miss caused by a wrong-attribute distractor, the
    filter cannot be worth it unless q exceeds the accuracy it protects.
    """
    print("\n" + "=" * 72)
    print("4. BREAK-EVEN for a hard prefilter")
    print("=" * 72)
    print(f"\nfilter keeps {surviving_frac:.1%} of candidates, so it removes "
          f"{1-surviving_frac:.1%} of distractors")
    print(f"but a misread deletes the true card. For a baseline top-1 of p, a "
          f"hard filter with\nread accuracy q gives at best q*(p + (1-p)*gain) "
          f"and at worst loses (1-q)*p outright.\n")
    print(f"  {'read acc q':>11s} {'kept of true':>13s}  {'verdict at p=42% (video)':s}")
    for q in [1.0, 0.95, 0.9, 0.8, 0.7, 0.5]:
        lost = (1 - q) * 0.42
        print(f"  {q:11.0%} {q:13.0%}  loses {lost:.1%} of current top-1 before any gain")


if __name__ == "__main__":
    cards = cardinfo()
    info = information_ceiling(cards)
    summary = {"ceiling": {k: dict(H=v[1], surviving=v[2], eff_bins=v[3]) for k, v in info.items()}}
    if not args.info_only:
        clean, sweep, clf, X, y = readability(cards)
        real = on_real_crops(cards, clf)
        break_even(info["attribute"][2])
        summary.update(clean_acc=float(clean), sweep=sweep,
                       real={k: dict(correct=v["correct"], n=v["n"], acc=v["acc"])
                             for k, v in real.items()})
    with open(os.path.join(RESULTS, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nwrote {os.path.join(RESULTS, 'summary.json')}")
