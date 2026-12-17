"""Stratified sample of Houston CONFIRMED groups + audit sheets.

Design: the 12 largest groups are a certainty stratum (taken whole, they carry a quarter of all
crops and are where pooling hides), the rest are stratified by best-accepted-sim and sampled at
random. Each sheet shows the labelled art, 8 crops spread across the group's ACCEPTED sim range
(so a pooled group shows as pooled), 2 of them turned over, and 3 distractors.

Caption shows the effective label straight from decisions_houston.jsonl -- Houston has no `relabel`
verdicts, so `card` IS the effective label and the YouTube caption bug cannot bite here.
"""
import json
import os
import random
import collections

import cv2
import numpy as np

H = os.path.expanduser("~/data/yt_tournament/houston")
MINED = os.path.join(H, "mined")
REPO = "/Users/anthonyl/Documents/Programming/github/p-projects/yugioh-one-shot-learning/.claude/worktrees/anthonyl+ar-pose-fixes"
GAL = os.path.join(REPO, "cardDatabaseFull")
OUT = "/Users/anthonyl/.claude/jobs/4a2748cc/tmp/h_sheets"

TW, TH, PAD, LAB = 226, 316, 7, 20
COLS, NSPREAD, NROT, NALT = 6, 8, 2, 3
SEED = 20261217
N_CERTAINTY = 12
ALLOC = {"S1": 16, "S2": 18, "S3": 26}

d = json.load(open("/Users/anthonyl/.claude/jobs/4a2748cc/tmp/h_pool.json"))
order, pg = d["order"], {int(k): v for k, v in d["per_group"].items()}

rows = [json.loads(l) for l in open(os.path.join(H, "manifest.jsonl"))]
by_pred = collections.defaultdict(list)
for r in rows:
    by_pred[r["top5"][0][0]].append(r)


def accepted(gi):
    v = pg[gi]
    crops = by_pred[order[gi]]
    if v["verdict"] == "confirmed":
        return crops
    rule = v["accept_rule"] or "all"
    if rule.startswith("sim>="):
        return [c for c in crops if c["sim"] >= float(rule.split(">=")[1])]
    if rule.startswith("h>="):
        return [c for c in crops if c["h"] >= float(rule.split(">=")[1])]
    return crops if rule == "all" else []


def stratum(v):
    return "S1" if v["sim_hi"] < 0.55 else ("S2" if v["sim_hi"] < 0.75 else "S3")


tot = sum(v["n_accepted"] for v in pg.values())
cert = [k for k, _ in sorted(pg.items(), key=lambda kv: -kv[1]["n_accepted"])[:N_CERTAINTY]]
rest = [k for k in pg if k not in set(cert)]
rng = random.Random(SEED)
picked = {"CERT": sorted(cert)}
for s, n in ALLOC.items():
    cand = sorted(k for k in rest if stratum(pg[k]) == s)
    picked[s] = sorted(rng.sample(cand, min(n, len(cand))))

print(f"certainty stratum: {N_CERTAINTY} groups, "
      f"{sum(pg[k]['n_accepted'] for k in cert)} crops "
      f"({100*sum(pg[k]['n_accepted'] for k in cert)/tot:.1f}% of all)")
for s in ("S1", "S2", "S3"):
    pool_g = [k for k in rest if stratum(pg[k]) == s]
    pool_c = sum(pg[k]["n_accepted"] for k in pool_g)
    samp_c = sum(pg[k]["n_accepted"] for k in picked[s])
    print(f"{s}: sampled {len(picked[s])}/{len(pool_g)} groups, "
          f"{samp_c}/{pool_c} crops ({100*samp_c/max(1,pool_c):.1f}% of stratum)")


def gallery_art(card):
    p = os.path.join(GAL, card)
    if not os.path.isdir(p):
        return None
    fs = sorted(f for f in os.listdir(p) if f.lower().endswith((".jpg", ".png")))
    return cv2.imread(os.path.join(p, fs[0])) if fs else None


def tile(cv, k, name, im, colour=(20, 20, 20)):
    c, rr = k % COLS, k // COLS
    y0 = PAD + rr * (TH + PAD + LAB)
    cv2.putText(cv, name[:34], (PAD + c * (TW + PAD), y0 + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, colour, 1, cv2.LINE_AA)
    if im is None:
        return
    sc = min(TW / im.shape[1], TH / im.shape[0])
    im = cv2.resize(im, (max(1, int(im.shape[1] * sc)), max(1, int(im.shape[0] * sc))),
                    interpolation=cv2.INTER_LANCZOS4)
    y = y0 + LAB + (TH - im.shape[0]) // 2
    x = PAD + c * (TW + PAD) + (TW - im.shape[1]) // 2
    cv[y:y + im.shape[0], x:x + im.shape[1]] = im


os.makedirs(OUT, exist_ok=True)
index = {}
for s, gis in picked.items():
    for gi in gis:
        v, crops = pg[gi], sorted(accepted(gi), key=lambda r: -r["sim"])
        step = max(1, (len(crops) - 1) // max(1, NSPREAD - 1)) if len(crops) > 1 else 1
        picks = (crops[::step] + [crops[-1]])[:NSPREAD] if len(crops) > 1 else crops
        alts = [c for c, _ in collections.Counter(
            cc for r in crops for cc, _ in r["top5"][1:]).most_common(NALT)]

        cells = [("LABELLED: " + v["card"], gallery_art(v["card"]))]
        for r in picks:
            cells.append((f"sim={r['sim']:.3f} h={r['h']}",
                          cv2.imread(os.path.join(MINED, r["file"]))))
        for r in picks[:NROT]:
            im = cv2.imread(os.path.join(MINED, r["file"]))
            cells.append((f"sim={r['sim']:.3f} ROT180",
                          cv2.rotate(im, cv2.ROTATE_180) if im is not None else None))
        for a in alts:
            cells.append(("alt: " + a, gallery_art(a)))

        rn = (len(cells) + COLS - 1) // COLS
        cv = np.full((rn * (TH + PAD + LAB) + PAD, COLS * (TW + PAD) + PAD, 3), 248, np.uint8)
        for k, (nm, im) in enumerate(cells):
            tile(cv, k, nm, im, (150, 20, 20) if k == 0 else (20, 20, 20))
        assert cv.shape[0] <= 1568 and cv.shape[1] <= 1568, cv.shape
        cv2.imwrite(os.path.join(OUT, f"h_g{gi:04d}.png"), cv)
        index[f"g{gi:04d}"] = {
            "group": gi, "stratum": s, "card": v["card"], "verdict": v["verdict"],
            "accept_rule": v["accept_rule"], "n_accepted": v["n_accepted"],
            "sim_hi": v["sim_hi"], "sim_lo": v["sim_lo"], "h_med": v["h_med"],
            "videos": v["videos"], "alts": alts, "note": v["note"],
            "shown_sims": [round(r["sim"], 3) for r in picks],
            "sheet": f"h_g{gi:04d}.png"}

json.dump(index, open(os.path.join(OUT, "h_index.json"), "w"), indent=1)
print(f"\n{len(index)} sheets -> {OUT}")
print(f"sampled crops total: {sum(v['n_accepted'] for v in index.values())} / {tot}")
