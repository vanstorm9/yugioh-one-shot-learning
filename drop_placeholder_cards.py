#!/usr/bin/env python3
"""
Remove cards whose database image is a CARD BACK from an index.

YGOPRODeck serves a generic card-back image for cards that have no artwork yet
(unreleased or promo entries).  Those rows are worse than useless in a retrieval
index: the image is not of the card, so the entry can never be identified
correctly, and any real photo of a card back matches them at ~0.99 similarity
because it genuinely is the same picture.

That is the root cause of the very first misclassification reported in this
project — a photo of a card back labelled "OddEyes Override Dragon" at 0.742.
`OddEyes-Override-Dragon` is one of these entries. No amount of detector work or
threshold tuning could fix it, because the index was asserting that a card back
is that card.

Detection is by embedding similarity to a known placeholder rather than by file
hash: the images are re-encoded per entry, so hashes differ slightly while the
embeddings sit at 0.995+.

Usage:
  python drop_placeholder_cards.py --dry-run
  python drop_placeholder_cards.py --index savedModels/dino_index_lora.faiss \
                                   --meta  savedModels/dino_meta_lora.json
"""

import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--index", default="savedModels/dino_index_lora.faiss")
ap.add_argument("--meta",  default="savedModels/dino_meta_lora.json")
ap.add_argument("--reference", default="Fireworks-Celebration,Ilios-the-Black-Sun-Dragon",
                help="Comma-separated cards known to carry a placeholder back image. More than "
                     "one is needed because the back is served at several croppings, which sit "
                     "well below --threshold of each other.")
ap.add_argument("--threshold", type=float, default=0.90,
                help="Cosine similarity to the nearest reference above which an entry is "
                     "treated as a card-back placeholder. On b6 the back entries sit at "
                     "0.970-1.000 of each other while no other card of 14,695 exceeds 0.70, "
                     "so 0.90 is inside that gap; 0.99 was not, and left two backs in.")
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()


def card_key(folder):
    p = folder.split("-")
    while p and p[-1].isdigit():
        p.pop()
    return "-".join(p).lower()


def export_vectors(index_path):
    """faiss must not share a process with torch/MPS, so export via subprocess."""
    cache = index_path + ".npy"
    if not (os.path.exists(cache)
            and os.path.getmtime(cache) >= os.path.getmtime(index_path)):
        subprocess.run(
            [sys.executable, "-c",
             "import sys, numpy as np, faiss;"
             "idx = faiss.read_index(sys.argv[1]);"
             "np.save(sys.argv[2], idx.reconstruct_n(0, idx.ntotal))",
             index_path, cache], check=True)
    return np.load(cache, mmap_mode="r")


VEC = export_vectors(args.index)
meta = json.load(open(args.meta))
assert len(meta) == VEC.shape[0], f"meta/index mismatch: {len(meta)} vs {VEC.shape[0]}"
print(f"{args.index}: {VEC.shape[0]} vectors, {len(meta)} meta rows")

# One clean row per card to compare against
seen, first_rows = set(), []
for i, m in enumerate(meta):
    if m["abs_path"] in seen:
        continue
    seen.add(m["abs_path"])
    first_rows.append(i)

refs = []
for name in args.reference.split(","):
    name = name.strip()
    row = next((i for i in first_rows if meta[i]["card_name"].startswith(name)), None)
    if row is None:
        # Expected on re-runs: an earlier pass already dropped this reference.
        print(f"reference card {name!r} not in the index, skipping")
        continue
    refs.append(np.asarray(VEC[row], dtype=np.float32))
if not refs:
    # Every reference already dropped: the index is clean, so this is success, not failure.
    print("no reference cards left in the index — already clean")
    sys.exit(0)
R = np.stack(refs)

bad_keys = set()
for i in first_rows:
    if float((R @ np.asarray(VEC[i], dtype=np.float32)).max()) >= args.threshold:
        bad_keys.add(card_key(meta[i]["card_name"]))

print(f"\n{len(bad_keys)} cards whose image is a card back:")
for k in sorted(bad_keys):
    print(f"  {k}")

drop = [i for i, m in enumerate(meta) if card_key(m["card_name"]) in bad_keys]
keep = [i for i in range(len(meta)) if i not in set(drop)]
print(f"\ndropping {len(drop)} of {len(meta)} index rows "
      f"({len(drop)/len(meta)*100:.2f}%), keeping {len(keep)}")

if args.dry_run:
    print("\n(dry run — nothing written)")
    sys.exit(0)

# Back the originals up before replacing them
for path in (args.index, args.meta):
    bak = path + ".withplaceholders"
    if not os.path.exists(bak):
        shutil.copy2(path, bak)
        print(f"backed up {path} -> {bak}")

new_meta = [meta[i] for i in keep]
json.dump(new_meta, open(args.meta, "w"))

np.save(args.index + ".keep.npy", np.asarray(VEC[keep], dtype=np.float32))
subprocess.run(
    [sys.executable, "-c",
     "import sys, numpy as np, faiss;"
     "V = np.load(sys.argv[1]);"
     "idx = faiss.IndexFlatIP(V.shape[1]);"
     "idx.add(V);"
     "faiss.write_index(idx, sys.argv[2])",
     args.index + ".keep.npy", args.index], check=True)
os.remove(args.index + ".keep.npy")

# The .npy search cache is now stale
cache = args.index + ".npy"
if os.path.exists(cache):
    os.remove(cache)
    print(f"removed stale cache {cache}")

print(f"\nwrote {args.index} ({len(keep)} vectors) and {args.meta}")
print("Card backs should now be handled by the detector's card_back class and the "
      "confidence gate, not matched to a bogus front.")
