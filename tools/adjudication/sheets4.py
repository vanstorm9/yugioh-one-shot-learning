"""Four predicted-card groups per sheet: 5 crops + predicted art + top-2 alternative per row.

Rationale: adjudicated groups have been highly homogeneous (12/12 consistent in most), so 5
samples spread across the similarity range are enough to establish group identity. Keeping the
canvas under 1568px on both axes means no downscale on read, so tiles stay at full 200x280 and
remain legible - that is what makes 4 groups per image possible instead of 1.

Usage: python3 -I sheets4.py <repo> <manifest.jsonl> <outdir> <start> <n_groups>
"""
import glob, json, os, sys
from collections import defaultdict
import cv2
import numpy as np

repo, manp, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
start, ngroups = int(sys.argv[4]), int(sys.argv[5])
SRC = os.path.join(os.environ.get("ADJ_ROOT") or os.path.expanduser("~/data/yt_tournament"), "mined")
os.makedirs(outdir, exist_ok=True)

rows = [json.loads(l) for l in open(manp)]
groups = defaultdict(list)
for r in rows:
    groups[r["top5"][0][0]].append(r)
order = sorted(groups.items(), key=lambda kv: -len(kv[1]))[start:start + ngroups]

TW, TH = 200, 280
NC = 5                     # crops per group
AW, ALTW = 200, 110
PAD = 8
ROWH = TH + 26
PER = 4                    # groups per sheet


def art(card, w):
    fs = sorted(glob.glob(os.path.join(repo, "cardDatabaseFull", card, "*.jpg"))
                + glob.glob(os.path.join(repo, "cardDatabaseFull", card, "*.png")))
    if not fs:
        return None
    im = cv2.imread(fs[0])
    return None if im is None else cv2.resize(im, (w, int(im.shape[0] * w / im.shape[1])))


index = []
for chunk in range(0, len(order), PER):
    batch = order[chunk:chunk + PER]
    W = PAD + NC * (TW + PAD) + AW + PAD + ALTW + PAD
    H = PAD + len(batch) * (ROWH + 14) + PAD
    cv = np.full((H, W, 3), 26, np.uint8)

    for gi, (card, rs) in enumerate(batch):
        gidx = start + chunk + gi
        rs_s = sorted(rs, key=lambda x: -x["sim"])
        pick = rs_s if len(rs_s) <= NC else [rs_s[round(i * (len(rs_s) - 1) / (NC - 1))] for i in range(NC)]
        y = PAD + gi * (ROWH + 14)
        cv2.putText(cv, f"[{gidx}] {card}  n={len(rs)}", (PAD, y + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 220, 255), 1, cv2.LINE_AA)
        yy = y + 18
        for i, r in enumerate(pick):
            im = cv2.imread(os.path.join(SRC, r["file"]))
            x = PAD + i * (TW + PAD)
            if im is not None:
                cv[yy:yy + TH, x:x + TW] = cv2.resize(im, (TW, TH), interpolation=cv2.INTER_CUBIC)
            cv2.putText(cv, f"{r['sim']:.3f} h{r['h']}", (x, yy + TH + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1, cv2.LINE_AA)
        x = PAD + NC * (TW + PAD)
        a = art(card, AW)
        if a is not None:
            h = min(a.shape[0], TH)
            cv[yy:yy + h, x:x + AW] = a[:h]
        cv2.putText(cv, "PREDICTED", (x, yy + TH + 14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (90, 255, 120), 1, cv2.LINE_AA)
        altc = defaultdict(int)
        for r in rs_s:
            for n, _ in r["top5"][1:3]:
                altc[n] += 1
        alt = max(altc, key=altc.get) if altc else None
        if alt:
            x2 = x + AW + PAD
            b = art(alt, ALTW)
            if b is not None:
                h = min(b.shape[0], TH)
                cv[yy:yy + h, x2:x2 + ALTW] = b[:h]
            cv2.putText(cv, alt[:17], (x2, yy + TH + 14), cv2.FONT_HERSHEY_SIMPLEX,
                        0.3, (150, 170, 255), 1, cv2.LINE_AA)
        index.append({"i": gidx, "card": card, "n": len(rs)})

    p = os.path.join(outdir, f"q{start + chunk:04d}.png")
    cv2.imwrite(p, cv)

json.dump(index, open(os.path.join(outdir, f"index4_{start}.json"), "w"), indent=1)
print(f"{len(index)} groups -> {len(range(0, len(order), PER))} sheets in {outdir}")
