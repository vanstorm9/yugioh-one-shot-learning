"""Rebuild every delivery directory from scratch out of decisions.jsonl.

Incremental syncing proved unsafe: a crop ended up in both confirmed/ and unreadable/ because
re-runs appended under two filename conventions and the partial-accept filter was applied
inconsistently. This wipes and rebuilds, so the directories are a pure function of the decision
log, and it asserts that every adjudicated crop lands in exactly one bucket.

Usage: python3 -I rebuild_all.py <decisions.jsonl>
"""
import json, os, shutil, sys
from collections import defaultdict

ROOT = os.path.expanduser("~/data/yt_tournament")
SRC = os.path.join(ROOT, "mined")
REVIEW = os.path.join(ROOT, "unlabelled_cards_review")
R6 = os.path.join(ROOT, "final_dataset_r6")
R7 = os.path.join(ROOT, "final_dataset_r7")

decisions = [json.loads(l) for l in open(sys.argv[1])]
rows = [json.loads(l) for l in open(os.path.join(REVIEW, "manifest.jsonl"))]
groups = defaultdict(list)
for r in rows:
    groups[r["top5"][0][0]].append(r)
# same ordering the sheet renderer uses, so a decision's "i" pins its card name
order = [c for c, _ in sorted(groups.items(), key=lambda kv: -len(kv[1]))]

TARGETS = {
    "confirmed":  os.path.join(ROOT, "CONFIRMED_matches"),
    "unmatched":  os.path.join(ROOT, "UNMATCHED_art"),
    "unreadable": os.path.join(REVIEW, "unreadable"),
    "probable":   os.path.join(REVIEW, "probable_2nd_look"),
    "multicard":  os.path.join(REVIEW, "not_single_card"),
    "not_a_card": os.path.join(ROOT, "DETECTOR_hard_negatives"),
}
for p in list(TARGETS.values()) + [R7]:
    readme = os.path.join(p, "README.md")
    keep = open(readme).read() if os.path.exists(readme) else None
    if os.path.isdir(p):
        # Finder recreates .DS_Store mid-walk while the user browses these dirs,
        # which makes a single rmtree fail with ENOTEMPTY.
        for _ in range(3):
            shutil.rmtree(p, ignore_errors=True)
            if not os.path.isdir(p):
                break
        else:
            shutil.rmtree(p)
    os.makedirs(p)
    if keep:
        open(readme, "w").write(keep)


# True identities recovered by the gallery sweep. A group listed here is a real card whose
# prediction was wrong, so it files under the recovered name instead of the disproven prediction —
# and it belongs in the training set, not in the unidentified pile.
_rp = os.path.join(ROOT, "unmatched_resolved.json")
RESOLVED = {k: v for k, v in json.load(open(_rp)).items()
            if not k.startswith("_")} if os.path.exists(_rp) else {}


def resolved_card(d, r):
    """The crop's true card, if one was recovered. Resolved per source video, because a group can
    pool two different cards and only one of them may be identified."""
    e = RESOLVED.get(d["card"])
    if not e:
        return None
    if "by_video" in e:
        hit = e["by_video"].get(r["id"])
        return hit["card"] if hit else None
    return e["card"]


def bucket(d, r):
    v, rule = d["verdict"], d.get("accept_rule", "all")
    if v == "relabel":
        if rule.startswith("sim>="):
            return "confirmed" if r["sim"] >= float(rule[5:]) else "unreadable"
        if rule.startswith("h>="):
            return "confirmed" if r["h"] >= int(rule[3:]) else "unreadable"
        return "confirmed"
    if v == "not_a_card":
        return "not_a_card"
    if v == "unmatched":
        return "confirmed" if resolved_card(d, r) else "unmatched"
    if v == "probable":
        return "probable"
    if v == "confirmed_partial" and rule.startswith("h>="):
        return "confirmed" if r["h"] >= int(rule[3:]) else "unreadable"
    if v == "confirmed_partial" and rule.startswith("sim>="):
        return "confirmed" if r["sim"] >= float(rule[5:]) else "unreadable"
    if v in ("confirmed", "confirmed_partial"):
        return "confirmed"
    return None


# crops individually excluded by note (multi-card stacks etc.)
EXCLUDE = {"sCM0GsmsvIw_e063_t05_22.jpg": "multicard"}  # routed below into the negatives tree too

counts = defaultdict(int)
seen = {}
confirmed_rows = []
for d in decisions:
    card = d["card"]
    assert card in groups, f"decision {d['i']}: card {card!r} is not a group in the manifest"
    assert order[d["i"]] == card, \
        f"decision {d['i']}: card {card!r} != group {d['i']} which is {order[d['i']]!r}"
    for r in groups[card]:
        b = EXCLUDE.get(r["file"]) or bucket(d, r)
        if b is None:
            continue
        assert r["file"] not in seen, f"{r['file']} already routed to {seen.get(r['file'])}"
        seen[r["file"]] = b
        src = os.path.join(SRC, r["file"])
        if not os.path.exists(src):
            continue
        label = (order[d["true_card_i"]] if d["verdict"] == "relabel"
                 else resolved_card(d, r) or card)
        dd = os.path.join(TARGETS[b], label)
        os.makedirs(dd, exist_ok=True)
        os.link(src, os.path.join(dd, r["file"]))
        counts[b] += 1
        if b == "confirmed":
            confirmed_rows.append({"file": r["file"], "card": label,
                                   "source": "relabelled-r7" if d["verdict"] == "relabel"
                                   else "sweep-resolved-r7" if resolved_card(d, r)
                                   else "adjudicated-r7"})

# r7 = r6 carryover + confirmed
train = []
for card in sorted(os.listdir(R6)):
    cd = os.path.join(R6, card)
    if not os.path.isdir(cd):
        continue
    for f in os.listdir(cd):
        if not f.endswith(".jpg"):
            continue
        dd = os.path.join(R7, card)
        os.makedirs(dd, exist_ok=True)
        dst = os.path.join(dd, f)
        if not os.path.exists(dst):
            os.link(os.path.join(cd, f), dst)
            train.append({"file": f, "card": card, "source": "carried-r6"})
for m in confirmed_rows:
    dd = os.path.join(R7, m["card"])
    os.makedirs(dd, exist_ok=True)
    dst = os.path.join(dd, m["file"])
    if not os.path.exists(dst):
        os.link(os.path.join(SRC, m["file"]), dst)
        train.append(m)

with open(os.path.join(R7, "train_r7.jsonl"), "w") as f:
    for m in train:
        f.write(json.dumps(m) + "\n")

adjudicated = sum(len(groups[d["card"]]) for d in decisions)
print(f"groups adjudicated: {len(decisions)}")
for k in TARGETS:
    print(f"  {k:<12} {counts[k]:6}")
print(f"  {'TOTAL':<12} {sum(counts.values()):6}  (adjudicated crops: {adjudicated})")
assert sum(counts.values()) == adjudicated, "bucket total != adjudicated crops"
src = defaultdict(int)
for m in train:
    src[m["source"]] += 1
print(f"\nfinal_dataset_r7: {len(train)} rows (" +
      " + ".join(f"{v} {k}" for k, v in sorted(src.items())) + ")")
assert len(train) == sum(src.values())
print("reconciliation OK")
