#!/usr/bin/env python3
"""
Side-by-side viewer and analysis for confusable cards.

For a chosen card it finds its nearest neighbours in the embedding space and
shows, per card, four views: the whole card and the art crop, each clean and
blurred.  It then reports how blur moves the similarities, which is the question
that matters — a pair that is distinguishable when sharp and indistinguishable
when blurred is the failure mode this project keeps running into.

Two things it is set up to test directly:

  whole card vs art crop   Dropping the art crop improved mean rank of the true
                           card ~20x, and this shows why: the art box discards
                           border colour, name and level stars, which are what
                           survive downsampling.
  blur sensitivity         On blurry video crops 36 distinct cards sit within
                           0.02 similarity above the truth, versus 0 on sharp
                           ones. The margin column shows that collapse per pair.

Controls:  n / SPACE next group, p previous, s save PNG, q quit

Usage:
  python compare_similar_cards.py                       # most confusable groups
  python compare_similar_cards.py --card "Arcana-Knight-Joker"
  python compare_similar_cards.py --card Stardust-Dragon --neighbours 5
  python compare_similar_cards.py --blur 3.0 --no-show  # analysis only
"""

import os
import sys
import json
import argparse

import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
os.chdir(REPO)

ap = argparse.ArgumentParser()
ap.add_argument("--card", default=None,
                help="Card to centre a group on (substring of the folder name). "
                     "Omitted: pick the most confusable groups automatically.")
ap.add_argument("--neighbours", type=int, default=4)
ap.add_argument("--groups",     type=int, default=6,
                help="How many auto-selected groups to page through")
ap.add_argument("--blur",       type=float, default=None,
                help="Gaussian sigma applied to the CARD before cropping. "
                     "Default matches the measured video regime.")
ap.add_argument("--downscale",  type=float, default=3.5,
                help="Shrink factor before blurring, as distance does")
ap.add_argument("--index",      default="savedModels/dino_index_lora.faiss")
ap.add_argument("--meta",       default="savedModels/dino_meta_lora.json")
ap.add_argument("--lora",       default="savedModels/dino_lora_holdout.pth")
ap.add_argument("--no-show",    action="store_true")
ap.add_argument("--aggregate",  type=int, default=0,
                help="Skip the viewer; tabulate over N random cards instead")
ap.add_argument("--out",        default=os.path.join(HERE, "results"))
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

# Art box used by the legacy crop, kept here so the two views can be compared.
ART_TOP, ART_BOT, ART_LEFT, ART_RIGHT = 0.20, 0.70, 0.20, 0.80


def card_key(folder):
    p = folder.split("-")
    while p and p[-1].isdigit():
        p.pop()
    return "-".join(p).lower()


# --- index vectors, one clean row per card ---------------------------------
def load_index(index_path, meta_path):
    """faiss must not share a process with torch/MPS, so export via subprocess."""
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
    vec = np.load(cache, mmap_mode="r")
    meta = json.load(open(meta_path))
    # first row per source image is the unaugmented copy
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
    return (np.asarray(vec[sel], dtype=np.float32),
            keys[first],
            [meta[i]["abs_path"] for i in sel],
            [meta[i]["card_name"] for i in sel])


print("loading index...", flush=True)
VEC, KEYS, PATHS, NAMES = load_index(args.index, args.meta)
print(f"  {len(KEYS)} cards")

from yugioh_utils import DINOv2Extractor

# Both embeddings are reported, because a single number from either is misleading
# on its own. ArcFace compresses the whole space toward 1.0 — a correct match
# scores 0.996 where a wrong one scores 0.986 — so its raw similarities look
# uniformly high and hide the structure. The frozen backbone spreads them out
# (0.908 vs 0.665) and is far easier to read, while LoRA is what actually ships.
EXTRACTORS = {"frozen": DINOv2Extractor(lora_checkpoint=None)}
if os.path.exists(args.lora):
    EXTRACTORS["lora"] = DINOv2Extractor(lora_checkpoint=args.lora)


# ---------------------------------------------------------------------------
# Views and degradation
# ---------------------------------------------------------------------------
def art_crop(card):
    h, w = card.shape[:2]
    return card[int(ART_TOP * h):int(ART_BOT * h), int(ART_LEFT * w):int(ART_RIGHT * w)]


def degrade(card, sigma, factor):
    """Shrink then blur, as distance and defocus do, then restore size."""
    h, w = card.shape[:2]
    if factor > 1.0:
        small = cv2.resize(card, (max(16, int(w / factor)), max(16, int(h / factor))),
                           interpolation=cv2.INTER_AREA)
    else:
        small = card
    if sigma > 0.3:
        k = int(sigma * 4) * 2 + 1
        small = cv2.GaussianBlur(small, (k, k), sigma)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


BLUR = 2.2 if args.blur is None else args.blur


def views(path):
    card = cv2.resize(cv2.imread(path), (500, 730))
    deg = degrade(card, BLUR, args.downscale)
    return {"card": card, "card_blur": deg,
            "art": art_crop(card), "art_blur": art_crop(deg)}


def embed(img, which="lora"):
    ex = EXTRACTORS.get(which) or EXTRACTORS["frozen"]
    return ex.extract_array(img)


def sharpness(img):
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


# ---------------------------------------------------------------------------
# Choose groups
# ---------------------------------------------------------------------------
def neighbours_of(i, k):
    sims = VEC @ VEC[i]
    sims[i] = -1
    order = np.argsort(-sims)[:k]
    return [(int(j), float(sims[j])) for j in order]


groups = []
if args.card:
    q = args.card.lower().replace(" ", "-")
    hits = [i for i, n in enumerate(NAMES) if q in n.lower()]
    if not hits:
        hits = [i for i, k in enumerate(KEYS) if q in k]
    if not hits:
        print(f"no card matching {args.card!r}")
        sys.exit(1)
    groups = [hits[0]]
    print(f"centre card: {NAMES[groups[0]]}")
else:
    # Most confusable = highest similarity to any other card. Sampled, because
    # the full pairwise matrix is 14.5k x 14.5k.
    rng = np.random.default_rng(0)
    samp = rng.choice(len(KEYS), size=min(2500, len(KEYS)), replace=False)
    best = []
    for i in samp:
        s = VEC @ VEC[i]
        s[i] = -1
        best.append((float(s.max()), int(i)))
    best.sort(reverse=True)
    groups = [i for _, i in best[:args.groups]]
    print(f"auto-selected {len(groups)} most-confusable groups "
          f"(top similarity {best[0][0]:.4f})")


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def analyse(i, k):
    """
    Model the retrieval that actually happens: a BLURRED query is matched against
    a CLEAN index.

    An earlier version of this compared sim(clean, blurred) for the true card
    against sim(clean, clean) for the neighbours, which is apples to oranges and
    made the margins meaningless. Both terms must share the same query.
    """
    nb = neighbours_of(i, k)
    ids = [i] + [j for j, _ in nb]
    v = {vid: views(PATHS[vid]) for vid in ids}

    per_emb = {}
    for which in EXTRACTORS:
        e = {vid: {kk: embed(im, which) for kk, im in v[vid].items()}
             for vid in ids}
        rows = []
        for j, idx_sim in nb:
            rows.append({
                "name": NAMES[j], "index_sim": idx_sim,
                # sharp query against the clean index: intrinsic confusability
                "card_sharpq": float(e[i]["card"] @ e[j]["card"]),
                "art_sharpq":  float(e[i]["art"] @ e[j]["art"]),
                # blurred query against the clean index: the real case
                "card_blurq":  float(e[i]["card_blur"] @ e[j]["card"]),
                "art_blurq":   float(e[i]["art_blur"] @ e[j]["art"]),
            })
        per_emb[which] = {
            "rows": rows,
            # the true card scored the same way, so margins are comparable
            "true_sharpq": 1.0,
            "true_blurq_card": float(e[i]["card_blur"] @ e[i]["card"]),
            "true_blurq_art": float(e[i]["art_blur"] @ e[i]["art"]),
        }
    main = "lora" if "lora" in per_emb else "frozen"
    return v, per_emb[main]["rows"], per_emb, nb


def print_analysis(i, per_emb, nb):
    print(f"\n{'='*94}")
    print(f"{NAMES[i]}")
    print(f"  blur sigma {BLUR}, downscale {args.downscale}x")
    print(f"  retrieval modelled as BLURRED query vs CLEAN index")
    print(f"{'='*94}")

    for which, d in per_emb.items():
        rows = d["rows"]
        print(f"\n  --- {which} embedding ---")
        print(f"  {'candidate':<42} {'whole card':>21}  {'art crop':>21}")
        print(f"  {'':<42} {'sharp q':>10}{'blur q':>11}  {'sharp q':>10}{'blur q':>11}")
        print("  " + "-" * 90)
        print(f"  {'TRUE CARD':<42} {1.0:>10.4f}{d['true_blurq_card']:>11.4f}"
              f"  {1.0:>10.4f}{d['true_blurq_art']:>11.4f}")
        for r in rows:
            print(f"  {r['name'][:42]:<42} {r['card_sharpq']:>10.4f}"
                  f"{r['card_blurq']:>11.4f}  {r['art_sharpq']:>10.4f}"
                  f"{r['art_blurq']:>11.4f}")
        print("  " + "-" * 90)
        for tag, tb, key_b, key_s in (
                ("whole card", d["true_blurq_card"], "card_blurq", "card_sharpq"),
                ("art crop",   d["true_blurq_art"],  "art_blurq",  "art_sharpq")):
            best_s = max(r[key_s] for r in rows)
            best_b = max(r[key_b] for r in rows)
            flag = "   <- WRONG CARD WINS" if tb - best_b <= 0 else ""
            print(f"  {tag:<11} margin: sharp query {1.0-best_s:+.4f}   "
                  f"blurred query {tb-best_b:+.4f}{flag}")


# ---------------------------------------------------------------------------
# Panel
# ---------------------------------------------------------------------------
def build_panel(i, v, rows, nb):
    """`v` is the {card_id: views} map from analyse(), so nothing is recomputed."""
    CW, CH = 200, 292          # card thumb
    AW, AH = 200, 146          # art thumb
    pad, top = 12, 58

    n = 1 + len(rows)
    col_w = CW * 2 + pad * 3
    W = col_w * min(n, 3) + pad
    R = (n + 2) // 3
    row_h = CH + AH + 92
    H = top + R * row_h + pad
    canvas = np.full((H, W, 3), 250, np.uint8)

    def put(img, x, y, w, h):
        canvas[y:y + h, x:x + w] = cv2.resize(img, (w, h))

    def label(t, x, y, scale=0.42, col=(30, 30, 30)):
        cv2.putText(canvas, t, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1,
                    cv2.LINE_AA)

    cv2.putText(canvas, f"{NAMES[i]}   (blur sigma {BLUR}, {args.downscale}x downscale)",
                (pad, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 1, cv2.LINE_AA)
    label("left = clean, right = blurred   |   n/space next, p prev, s save, q quit",
          pad, 44, 0.42, (110, 110, 110))

    all_ids = [i] + [j for j, _ in nb]

    for c, vid in enumerate(all_ids):
        gx = pad + (c % 3) * col_w
        gy = top + (c // 3) * row_h
        vv = v[vid]
        put(vv["card"], gx, gy, CW, CH)
        put(vv["card_blur"], gx + CW + pad, gy, CW, CH)
        put(vv["art"], gx, gy + CH + 6, AW, AH)
        put(vv["art_blur"], gx + AW + pad, gy + CH + 6, AW, AH)

        ty = gy + CH + AH + 26
        tag = "QUERY" if vid == i else f"sim {nb[c-1][1]:.4f}"
        label(f"{tag}  {NAMES[vid][:34]}", gx, ty, 0.44,
              (0, 110, 0) if vid == i else (0, 0, 160))
        if vid != i:
            r = rows[c - 1]
            label(f"card sharpq {r['card_sharpq']:.3f}  blurq {r['card_blurq']:.3f}",
                  gx, ty + 16)
            label(f"art  sharpq {r['art_sharpq']:.3f}  blurq {r['art_blurq']:.3f}",
                  gx, ty + 30)
        else:
            label(f"sharp {sharpness(vv['card']):.0f} -> "
                  f"{sharpness(vv['card_blur']):.0f}", gx, ty + 16)
    return canvas


def aggregate(n):
    """
    How often does a wrong card outrank the true one, over N random cards?
    Reported for whole card vs art crop and sharp vs blurred query, which is the
    comparison that decided the pipeline's crop.
    """
    rng = np.random.default_rng(1)
    picks = rng.choice(len(KEYS), size=min(n, len(KEYS)), replace=False)
    acc = {}
    for c, i in enumerate(picks, 1):
        _, _, per_emb, _ = analyse(int(i), args.neighbours)
        for which, d in per_emb.items():
            a = acc.setdefault(which, {k: [] for k in
                                       ("card_sharp", "card_blur",
                                        "art_sharp", "art_blur")})
            rows = d["rows"]
            a["card_sharp"].append(1.0 - max(r["card_sharpq"] for r in rows))
            a["card_blur"].append(d["true_blurq_card"]
                                  - max(r["card_blurq"] for r in rows))
            a["art_sharp"].append(1.0 - max(r["art_sharpq"] for r in rows))
            a["art_blur"].append(d["true_blurq_art"]
                                 - max(r["art_blurq"] for r in rows))
        if c % 10 == 0:
            print(f"  {c}/{len(picks)}", flush=True)

    print(f"\n{'='*78}")
    print(f"AGGREGATE over {len(picks)} cards, {args.neighbours} nearest neighbours each")
    print(f"blur sigma {BLUR}, downscale {args.downscale}x, "
          f"retrieval = blurred query vs clean index")
    print(f"{'='*78}")
    print(f"{'embedding':<9} {'view':<11} {'query':<8} {'median margin':>14} "
          f"{'wrong card wins':>16}")
    print("-" * 78)
    for which, a in acc.items():
        for view in ("card", "art"):
            for q in ("sharp", "blur"):
                m = np.array(a[f"{view}_{q}"])
                lose = 100.0 * (m <= 0).mean()
                print(f"{which:<9} {('whole card' if view=='card' else 'art crop'):<11} "
                      f"{q:<8} {np.median(m):>+14.4f} {lose:>15.1f}%")
        print("-" * 78)
    json.dump({w: {k: list(map(float, v)) for k, v in a.items()}
               for w, a in acc.items()},
              open(os.path.join(args.out, "aggregate.json"), "w"), indent=2)
    print(f"wrote {os.path.join(args.out, 'aggregate.json')}")


def main():
    if args.aggregate:
        aggregate(args.aggregate)
        return
    idx = 0
    while 0 <= idx < len(groups):
        i = groups[idx]
        v, rows, per_emb, nb = analyse(i, args.neighbours)
        print_analysis(i, per_emb, nb)
        panel = build_panel(i, v, rows, nb)
        out = os.path.join(args.out, f"group_{KEYS[i]}.png")
        cv2.imwrite(out, panel)
        print(f"\n  panel -> {out}")

        if args.no_show:
            idx += 1
            continue
        cv2.imshow("similar cards: clean vs blurred", panel)
        while True:
            k = cv2.waitKey(0) & 0xFF
            if k in (ord("q"), 27):
                cv2.destroyAllWindows()
                return
            if k in (ord("n"), ord(" ")):
                idx += 1
                break
            if k == ord("p"):
                idx = max(0, idx - 1)
                break
            if k == ord("s"):
                print(f"  saved {out}")
                break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
