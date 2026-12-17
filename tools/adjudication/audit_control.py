"""Negative control for the Houston audit screeners.

Both screeners returned 100% `match`. That is only meaningful if they can detect a mislabel at all,
so this re-renders already-screened groups with the WRONG card in the LABELLED tile. A screener that
calls a planted swap `match` is rubber-stamping and its clean verdicts carry no weight.

Sheets are named by a shuffled control id so the screener cannot infer which are planted.
Streams manifest.jsonl and keeps only the groups under test, to stay inside the RAM budget.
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
TMP = "/Users/anthonyl/.claude/jobs/4a2748cc/tmp"
OUT = os.path.join(TMP, "h_control")

TW, TH, PAD, LAB = 226, 316, 7, 20
COLS, NSPREAD, NROT, NALT = 6, 8, 2, 3
SEED = 777

# groups both screeners called `match`, spanning high- and medium-confidence calls
CLEAN = [0, 4, 6, 10, 11, 12, 13, 19, 29, 40, 58, 70,
         165, 197, 204, 211, 222, 227, 235, 269, 287, 298, 359, 360]

pool = json.load(open(os.path.join(TMP, "h_pool.json")))
order, pg = pool["order"], {int(k): v for k, v in pool["per_group"].items()}

rng = random.Random(SEED)
sel = rng.sample(CLEAN, 12)
planted = set(rng.sample(sel, 6))          # half get a wrong LABELLED tile

# pick each planted group a decoy of the SAME frame family where possible: use another
# sampled group's card, which keeps the swap plausible rather than absurd.
others = [pg[g]["card"] for g in CLEAN]
decoy = {}
for g in planted:
    cand = [c for c in others if c != pg[g]["card"]]
    decoy[g] = rng.choice(cand)

want_preds = {order[g] for g in sel}
crops_by_pred = collections.defaultdict(list)
with open(os.path.join(H, "manifest.jsonl")) as fh:
    for line in fh:
        if '"pred"' not in line:
            continue
        r = json.loads(line)
        p = r["top5"][0][0]
        if p in want_preds:
            crops_by_pred[p].append(r)


def accepted(gi):
    v, crops = pg[gi], crops_by_pred[order[gi]]
    if v["verdict"] == "confirmed":
        return crops
    rule = v["accept_rule"] or "all"
    if rule.startswith("sim>="):
        return [c for c in crops if c["sim"] >= float(rule.split(">=")[1])]
    if rule.startswith("h>="):
        return [c for c in crops if c["h"] >= float(rule.split(">=")[1])]
    return crops if rule == "all" else []


def gallery_art(card):
    d = os.path.join(GAL, card)
    if not os.path.isdir(d):
        return None
    fs = sorted(f for f in os.listdir(d) if f.lower().endswith((".jpg", ".png")))
    return cv2.imread(os.path.join(d, fs[0])) if fs else None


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
ids = [f"c{n:02d}" for n in range(len(sel))]
rng.shuffle(ids)
truth = {}
for cid, gi in zip(ids, sel):
    shown = decoy[gi] if gi in planted else pg[gi]["card"]
    crops = sorted(accepted(gi), key=lambda r: -r["sim"])
    step = max(1, (len(crops) - 1) // max(1, NSPREAD - 1)) if len(crops) > 1 else 1
    picks = (crops[::step] + [crops[-1]])[:NSPREAD] if len(crops) > 1 else crops
    alts = [c for c, _ in collections.Counter(
        cc for r in crops for cc, _ in r["top5"][1:]).most_common(NALT)]
    if gi in planted and pg[gi]["card"] not in alts:
        alts[-1] = pg[gi]["card"]       # the true card must be reachable as an alt

    cells = [("LABELLED: " + shown, gallery_art(shown))]
    for r in picks:
        cells.append((f"sim={r['sim']:.3f} h={r['h']}", cv2.imread(os.path.join(MINED, r["file"]))))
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
    cv2.imwrite(os.path.join(OUT, f"{cid}.png"), cv)
    truth[cid] = {"group": gi, "true_card": pg[gi]["card"], "shown_card": shown,
                  "planted": gi in planted, "alts": alts}

json.dump(truth, open(os.path.join(TMP, "h_control_truth.json"), "w"), indent=1)
print(f"{len(truth)} control sheets -> {OUT}")
print(f"planted (should be called mismatch): {sorted(c for c, t in truth.items() if t['planted'])}")
print(f"honest  (should be called match):    {sorted(c for c, t in truth.items() if not t['planted'])}")
