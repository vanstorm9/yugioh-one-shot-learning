#!/usr/bin/env python3
"""
Clean the eval_real manifest.

eval_real_world/images was scraped by keyword, so filename labels are only a
hint: some images are not cards at all (cosplay, stock photos) and some are a
*different* card that merely contains the search term.  Both kinds of error make
the eval set useless for tuning, so the decisions below were made by eye from
the verification montage and are recorded explicitly so they can be audited and
re-applied after a rebuild.

Usage:
  python clean_eval_real.py            # apply
  python clean_eval_real.py --dry-run
"""

import os
import json
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("--evalset", default="eval_real")
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()

# Not a photo of a card -> remove from the eval set entirely.
DROP = {
    "dark_magician_girl_071.png": "cosplay photo, not a card",
    "dark_magician_girl_072.png": "cosplay photo, not a card",
    "dark_magician_girl_073.png": "cosplay photo, not a card",
    "kuriboh_047.png":            "promotional sign/poster, not a card",
    "raigeki_056.png":            "stock photo of a soldier, not a card",
    "raigeki_058.png":            "stock photo of a soldier, not a card",
    "monster_reborn_084.png":     'unidentified Spell Card "Monster Reborn" variant',
}

# Genuinely a card, but a different one than the filename implies.
RELABEL = {
    "dark_magician_041.png":  "Dark-Magician-the-Magician-of-Black-Magic",
    "kuriboh_053.png":        "Magikuriboh",
    "kuriboh_054.png":        "Detonating-Kuriboh",
    "monster_reborn_080.png": "Monster-Reborn-Reborn",
    "monster_reborn_083.png": "Monster-Reborn-Reborn",
}

path = os.path.join(args.evalset, "manifest.json")
manifest = json.load(open(path))
by_file = {m["file"]: m for m in manifest}

for f in list(DROP) + list(RELABEL):
    if f not in by_file:
        print(f"  note: {f} not in manifest (already cleaned or not extracted)")

kept, dropped, relabelled = [], [], []
for m in manifest:
    f = m["file"]
    if f in DROP:
        dropped.append((f, DROP[f]))
        continue
    if f in RELABEL and m["label"] != RELABEL[f]:
        relabelled.append((f, m["label"], RELABEL[f]))
        m["label"] = RELABEL[f]
    kept.append(m)

print(f"\ndropped {len(dropped)}:")
for f, why in dropped:
    print(f"  - {f:<30} {why}")
print(f"\nrelabelled {len(relabelled)}:")
for f, old, new in relabelled:
    print(f"  ~ {f:<30} {old} -> {new}")

from collections import Counter
print(f"\nkept {len(kept)} crops:")
for card, n in Counter(m["label"] for m in kept).most_common():
    print(f"  {card:<45} {n}")

if args.dry_run:
    print("\n(dry run — nothing written)")
else:
    json.dump(kept, open(path, "w"), indent=2)
    # Remove dropped crop files so montages/rebuilds stay consistent
    crops = os.path.join(args.evalset, "crops")
    for f, _ in dropped:
        p = os.path.join(crops, f)
        if os.path.exists(p):
            os.remove(p)
    print(f"\nwrote {path}")
