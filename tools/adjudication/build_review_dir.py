"""Curate the probe-kept unlabelled crops into a browsable tree for manual review.

Hardlinks (not copies) into two parallel views of the same 50,013 crops:
  by_predicted_card/  - the model's top-1 guess, one folder per card, best match first.
                        Confirming or rejecting a folder at a glance is the cheap unit of work.
  by_confidence/      - banded by the cardness probe's p_card, to audit the probe itself.

Filenames are prefixed so a plain name sort is a meaningful sort.
"""
import json, os, re, sys
from collections import defaultdict

SRC = os.path.expanduser("~/data/yt_tournament/mined")
OUT = os.path.expanduser("~/data/yt_tournament/unlabelled_cards_review")
ROWS = os.path.expanduser("~/.claude/jobs/4a2748cc/tmp/labels/cards_remaining.jsonl")
MIN_GROUP = 20

rows = [json.loads(l) for l in open(ROWS)]
print(f"{len(rows)} probe-kept crops")

groups = defaultdict(list)
for r in rows:
    groups[r["top5"][0][0]].append(r)

BANDS = [(0.95, 1.01, "p95-100"), (0.85, 0.95, "p85-95"), (0.70, 0.85, "p70-85"),
         (0.50, 0.70, "p50-70"), (0.30, 0.50, "p30-50"), (0.00, 0.30, "p15-30")]


def link(src, dst):
    if os.path.exists(dst):
        return 0
    try:
        os.link(src, dst)
        return 1
    except OSError:
        return 0


made = missing = 0
# --- view 1: by predicted card -------------------------------------------------
big = {k: v for k, v in groups.items() if len(v) >= MIN_GROUP}
small = {k: v for k, v in groups.items() if len(v) < MIN_GROUP}
base = os.path.join(OUT, "by_predicted_card")
os.makedirs(base, exist_ok=True)
for card, rs in big.items():
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", card)
    d = os.path.join(base, f"{safe}__n{len(rs)}")
    os.makedirs(d, exist_ok=True)
    for r in sorted(rs, key=lambda x: -x["sim"]):
        s = os.path.join(SRC, r["file"])
        if not os.path.exists(s):
            missing += 1
            continue
        made += link(s, os.path.join(d, f"sim{r['sim']:.3f}_h{r['h']:04d}_{r['file']}"))

d = os.path.join(base, "_ungrouped_under20")
os.makedirs(d, exist_ok=True)
for card, rs in small.items():
    for r in rs:
        s = os.path.join(SRC, r["file"])
        if not os.path.exists(s):
            missing += 1
            continue
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", card)
        made += link(s, os.path.join(d, f"sim{r['sim']:.3f}_{safe}_{r['file']}"))

# --- view 2: by probe confidence -----------------------------------------------
base = os.path.join(OUT, "by_confidence")
for lo, hi, name in BANDS:
    os.makedirs(os.path.join(base, name), exist_ok=True)
for r in rows:
    p = r["p_card"]
    name = next(n for lo, hi, n in BANDS if lo <= p < hi)
    s = os.path.join(SRC, r["file"])
    if not os.path.exists(s):
        continue
    made += link(s, os.path.join(base, name,
                                f"p{p:.3f}_sim{r['sim']:.3f}_h{r['h']:04d}_{r['file']}"))

with open(os.path.join(OUT, "manifest.jsonl"), "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")

print(f"hardlinks created: {made}")
print(f"source files missing: {missing}")
print(f"groups >= {MIN_GROUP}: {len(big)}  covering {sum(len(v) for v in big.values())} crops")
print(f"groups <  {MIN_GROUP}: {len(small)} covering {sum(len(v) for v in small.values())} crops")
