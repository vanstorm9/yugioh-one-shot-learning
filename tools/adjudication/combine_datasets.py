"""Merge per-tournament adjudicated datasets into one training list.

Each tournament's rebuild writes its own `train_*.jsonl` with crop paths relative to that
tournament's dataset directory, so the lists cannot simply be concatenated. This resolves every
row to an absolute path (which `finetune_arcface.py` joins through unchanged) and drops rows whose
crop is not on disk, so a half-finished rebuild fails loudly here rather than mid-epoch.

  python tools/adjudication/combine_datasets.py out.jsonl a/train_a.jsonl b/train_b.jsonl
"""
import collections
import json
import os
import sys


def rows_of(path):
    """Yield (absolute crop path, card, source) for each row of one dataset list."""
    base = os.path.dirname(os.path.abspath(path))
    for line in open(path):
        r = json.loads(line)
        p = os.path.join(base, r["file"])
        if not os.path.exists(p):
            p = os.path.join(base, r["card"], r["file"])
        yield p, r["card"], r.get("source", "?")


def main():
    out, inputs = sys.argv[1], sys.argv[2:]
    if not inputs:
        sys.exit(__doc__)
    seen, kept, missing = set(), [], collections.Counter()
    for path in inputs:
        n0 = len(kept)
        for p, card, source in rows_of(path):
            if not os.path.exists(p):
                missing[path] += 1
                continue
            if p in seen:          # the same crop listed by two tournaments
                continue
            seen.add(p)
            kept.append({"file": p, "card": card, "source": source})
        print(f"{os.path.basename(path):<28} +{len(kept)-n0:6d} rows"
              + (f"  ({missing[path]} missing on disk)" if missing[path] else ""))

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")
    cards = {r["card"] for r in kept}
    print(f"\n{out}: {len(kept)} rows / {len(cards)} classes")
    print("sources:", dict(collections.Counter(r["source"] for r in kept)))
    if sum(missing.values()):
        sys.exit(f"ERROR: {sum(missing.values())} listed crops are not on disk")


if __name__ == "__main__":
    main()
