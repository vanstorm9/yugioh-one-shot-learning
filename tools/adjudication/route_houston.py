#!/usr/bin/env python3
"""Rebuild the Houston round's delivery directories from its own decision log.

A separate router rather than a flag on rebuild_all.py: that script hardcodes the r7 root and
resolves a decision's card name through r7's manifest, so running it against a Houston log would
pin Houston indices to r7 card names and wipe the finished r7 buckets on the way. Nothing here
touches anything outside ADJ_ROOT.

Verdict and accept_rule semantics are copied from rebuild_all.py so the two rounds agree. Wipes
and rebuilds, so the directories stay a pure function of the log, and asserts that every
adjudicated crop lands in exactly one bucket.

Usage: python3 -I route_houston.py <decisions_houston.jsonl> [--carry-from final_dataset_r7]
"""
import argparse
import json
import os
import shutil
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("decisions")
ap.add_argument("--root", default=os.environ.get("ADJ_ROOT")
                or os.path.expanduser("~/data/yt_tournament/houston"))
ap.add_argument("--carry-from", default=os.path.expanduser("~/data/yt_tournament/final_dataset_r7"),
                help="previous round to carry forward; '' to build Houston-only")
ap.add_argument("--out-round", default="final_dataset_r8")
a = ap.parse_args()

ROOT = os.path.expanduser(a.root)
SRC = os.path.join(ROOT, "mined")
REVIEW = os.path.join(ROOT, "unlabelled_cards_review")
OUT = os.path.join(ROOT, a.out_round)

decisions = [json.loads(l) for l in open(a.decisions) if l.strip()]
rows = [json.loads(l) for l in open(os.path.join(ROOT, "manifest.jsonl"))]
groups = defaultdict(list)
for r in rows:
    groups[r["top5"][0][0]].append(r)
# the ordering sheets4.py uses, so a decision's "i" pins its card name
order = [c for c, _ in sorted(groups.items(), key=lambda kv: -len(kv[1]))]

TARGETS = {
    "confirmed":  os.path.join(ROOT, "CONFIRMED_matches"),
    "unmatched":  os.path.join(ROOT, "UNMATCHED_art"),
    "unreadable": os.path.join(REVIEW, "unreadable"),
    "probable":   os.path.join(REVIEW, "probable_2nd_look"),
    "multicard":  os.path.join(REVIEW, "not_single_card"),
    "not_a_card": os.path.join(ROOT, "DETECTOR_hard_negatives"),
}
for p in list(TARGETS.values()) + [OUT]:
    if os.path.isdir(p):
        # Finder recreates .DS_Store mid-walk, which makes a single rmtree fail with ENOTEMPTY
        for _ in range(3):
            shutil.rmtree(p, ignore_errors=True)
            if not os.path.isdir(p):
                break
        else:
            shutil.rmtree(p)
    os.makedirs(p)


def bucket(d, r):
    v, rule = d["verdict"], d.get("accept_rule", "all")
    if v == "not_a_card":
        return "not_a_card"
    if v == "unmatched":
        return "unmatched"
    if v == "probable":
        return "probable"
    if v in ("confirmed_partial", "relabel"):
        if rule.startswith("sim>="):
            return "confirmed" if r["sim"] >= float(rule[5:]) else "unreadable"
        if rule.startswith("h>="):
            return "confirmed" if r["h"] >= int(rule[3:]) else "unreadable"
        return "confirmed"
    if v == "confirmed":
        return "confirmed"
    return None


counts, seen, confirmed_rows = defaultdict(int), {}, []
for d in decisions:
    card = d["card"]
    assert card in groups, f"decision {d['i']}: card {card!r} is not a group in the manifest"
    assert order[d["i"]] == card, \
        f"decision {d['i']}: card {card!r} != group {d['i']} which is {order[d['i']]!r}"
    label = order[d["true_card_i"]] if d["verdict"] == "relabel" else card
    for r in groups[card]:
        b = bucket(d, r)
        if b is None:
            continue
        assert r["file"] not in seen, f"{r['file']} already routed to {seen.get(r['file'])}"
        seen[r["file"]] = b
        src = os.path.join(SRC, r["file"])
        if not os.path.exists(src):
            continue
        dd = os.path.join(TARGETS[b], label)
        os.makedirs(dd, exist_ok=True)
        os.link(src, os.path.join(dd, r["file"]))
        counts[b] += 1
        if b == "confirmed":
            confirmed_rows.append({"file": r["file"], "card": label,
                                   "source": "relabelled-houston" if d["verdict"] == "relabel"
                                   else "adjudicated-houston"})

train = []
if a.carry_from and os.path.isdir(a.carry_from):
    for card in sorted(os.listdir(a.carry_from)):
        cd = os.path.join(a.carry_from, card)
        if not os.path.isdir(cd):
            continue
        for f in os.listdir(cd):
            if not f.endswith(".jpg"):
                continue
            dd = os.path.join(OUT, card)
            os.makedirs(dd, exist_ok=True)
            dst = os.path.join(dd, f)
            if not os.path.exists(dst):
                os.link(os.path.join(cd, f), dst)
                train.append({"file": f, "card": card,
                              "source": f"carried-{os.path.basename(a.carry_from)}"})
for m in confirmed_rows:
    dd = os.path.join(OUT, m["card"])
    os.makedirs(dd, exist_ok=True)
    dst = os.path.join(dd, m["file"])
    if not os.path.exists(dst):
        os.link(os.path.join(SRC, m["file"]), dst)
        train.append(m)

with open(os.path.join(OUT, "train_houston.jsonl"), "w") as f:
    for m in train:
        f.write(json.dumps(m) + "\n")

adjudicated = sum(len(groups[d["card"]]) for d in decisions)
print(f"groups adjudicated: {len(decisions)} of {len(order)}")
for k in TARGETS:
    print(f"  {k:<12} {counts[k]:7}")
print(f"  {'TOTAL':<12} {sum(counts.values()):7}  (adjudicated crops: {adjudicated})")
assert sum(counts.values()) == adjudicated, "bucket total != adjudicated crops"
src = defaultdict(int)
for m in train:
    src[m["source"]] += 1
print(f"\n{a.out_round}: {len(train)} rows (" +
      " + ".join(f"{v} {k}" for k, v in sorted(src.items())) + ")")
print("reconciliation OK")
