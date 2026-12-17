"""Emit one CSV row per mined crop, keyed by <card-name>/<file-name>.

The delivery directories are rebuilt from scratch on every adjudication run and will eventually be
merged into one training set, at which point the bucket a crop came from is no longer visible on
disk. This ledger freezes that provenance: given a crop's key it answers which group adjudicated it,
on what verdict and threshold, what its similarity and pixel height were, and whether it made the
r7 training set. Re-run it after rebuild_all.py so the two stay in step.

Tiers: tier1 = whole-group confirm (no per-crop threshold). tier2 = the accepted slice of a
confirmed_partial or relabel, i.e. admitted by a sim/height cut. r6 = carried over from the previous
round, never adjudicated here. Everything else is not in the training set and `bucket` says why.

Usage: python3 -I build_ledger.py <decisions.jsonl> [out.csv]
"""
import csv, json, os, sys
from collections import defaultdict

ROOT = os.environ.get("ADJ_ROOT") or os.path.expanduser("~/data/yt_tournament")
REVIEW = os.path.join(ROOT, "unlabelled_cards_review")
R7 = os.path.join(ROOT, "final_dataset_r7")

decisions = [json.loads(l) for l in open(sys.argv[1])]
out_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "crop_ledger_r7.csv")

rows = [json.loads(l) for l in open(os.path.join(REVIEW, "manifest.jsonl"))]
groups = defaultdict(list)
for r in rows:
    groups[r["top5"][0][0]].append(r)
order = [c for c, _ in sorted(groups.items(), key=lambda kv: -len(kv[1]))]

# Where each bucket's crops live now, relative to ROOT, so a key can be resolved to a path today.
BUCKET_DIR = {
    "confirmed": "CONFIRMED_matches",
    "unmatched": "UNMATCHED_art",
    "unreadable": "unlabelled_cards_review/unreadable",
    "probable": "unlabelled_cards_review/probable_2nd_look",
    "multicard": "unlabelled_cards_review/not_single_card",
    "not_a_card": "DETECTOR_hard_negatives",
}
EXCLUDE = {"sCM0GsmsvIw_e063_t05_22.jpg": "multicard"}

# Same resolution file rebuild_all.py uses, so the ledger's card and path match the directory tree.
_rp = os.path.join(ROOT, "unmatched_resolved.json")
RESOLVED = {k: v for k, v in json.load(open(_rp)).items()
            if not k.startswith("_")} if os.path.exists(_rp) else {}


def resolution(d, r):
    """The crop's recovered identity entry, if any. Per source video: a group can pool two cards
    and only one of them may be identified."""
    e = RESOLVED.get(d["card"])
    if not e:
        return None
    if "by_video" in e:
        return e["by_video"].get(r["id"])
    return e


def bucket(d, r):
    """Identical routing to rebuild_all.py; kept in sync by the assertion at the end."""
    v, rule = d["verdict"], d.get("accept_rule", "all")
    if v == "relabel":
        if rule.startswith("sim>="):
            return "confirmed" if r["sim"] >= float(rule[5:]) else "unreadable"
        if rule.startswith("h>="):
            return "confirmed" if r["h"] >= int(rule[3:]) else "unreadable"
        return "confirmed"
    if v == "unmatched":
        return "confirmed" if resolution(d, r) else "unmatched"
    if v in ("not_a_card", "probable"):
        return v
    if v == "confirmed_partial" and rule.startswith("h>="):
        return "confirmed" if r["h"] >= int(rule[3:]) else "unreadable"
    if v == "confirmed_partial" and rule.startswith("sim>="):
        return "confirmed" if r["sim"] >= float(rule[5:]) else "unreadable"
    if v in ("confirmed", "confirmed_partial"):
        return "confirmed"
    return None


in_r7 = {}
for line in open(os.path.join(R7, "train_r7.jsonl")):
    m = json.loads(line)
    in_r7[(m["card"], m["file"])] = m["source"]

by_card = {d["card"]: d for d in decisions}
for d in decisions:
    assert order[d["i"]] == d["card"], f"decision {d['i']} does not pin group {d['card']!r}"

FIELDS = ["key", "card", "file", "tier", "bucket", "in_r7", "source", "verdict", "accept_rule",
          "group_i", "predicted_card", "resolution_confidence", "negative_kind", "sim", "h", "w",
          "p_card", "gate", "video_id", "event", "top2_card", "top2_sim", "path"]

seen = set()
counts = defaultdict(int)
with open(out_path, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=FIELDS)
    w.writeheader()
    for r in rows:
        pred = r["top5"][0][0]
        d = by_card.get(pred)
        b = (EXCLUDE.get(r["file"]) or bucket(d, r)) if d else "unadjudicated"
        card = order[d["true_card_i"]] if d and d["verdict"] == "relabel" else pred
        conf = ""
        res = resolution(d, r) if d and d["verdict"] == "unmatched" else None
        if res:
            card, conf = res["card"], res["confidence"]
        if b == "confirmed":
            # a sweep-resolved group is accepted whole, like a plain confirm
            tier = "tier1" if d["verdict"] in ("confirmed", "unmatched") else "tier2"
        else:
            tier = ""
        src = in_r7.get((card, r["file"]), "")
        assert r["file"] not in seen, f"{r['file']} appears twice"
        seen.add(r["file"])
        counts[b] += 1
        counts["tier:" + tier if tier else "tier:none"] += 1
        w.writerow({
            "key": f"{card}/{r['file']}", "card": card, "file": r["file"], "tier": tier,
            "bucket": b, "in_r7": "yes" if src else "no", "source": src,
            "verdict": d["verdict"] if d else "", "accept_rule": d.get("accept_rule", "") if d else "",
            "group_i": d["i"] if d else "", "predicted_card": pred,
            "resolution_confidence": conf,
            "negative_kind": (d.get("negative_kind", "") if d else ""),
            "sim": r["sim"], "h": r["h"], "w": r["w"], "p_card": r.get("p_card", ""),
            "gate": r["gate"], "video_id": r["id"], "event": r["event"],
            "top2_card": r["top5"][1][0] if len(r["top5"]) > 1 else "",
            "top2_sim": r["top5"][1][1] if len(r["top5"]) > 1 else "",
            "path": os.path.join(BUCKET_DIR[b], card, r["file"]) if b in BUCKET_DIR else "mined/" + r["file"],
        })
    # r6 carryover never passed through this adjudication, so it has no manifest row.
    for (card, f), src in sorted(in_r7.items()):
        if src != "carried-r6":
            continue
        counts["carried-r6"] += 1
        counts["tier:r6"] += 1
        w.writerow({"key": f"{card}/{f}", "card": card, "file": f, "tier": "r6",
                    "bucket": "carried-r6", "in_r7": "yes", "source": src, "verdict": "",
                    "accept_rule": "", "group_i": "", "predicted_card": "", "negative_kind": "",
                    "sim": "", "h": "", "w": "", "p_card": "", "gate": "", "video_id": f.split("_e")[0],
                    "event": "", "top2_card": "", "top2_sim": "",
                    "path": os.path.join("final_dataset_r7", card, f)})

print(f"wrote {out_path}")
for k in sorted(counts):
    print(f"  {k:<16} {counts[k]:6}")
r7_rows = sum(counts[k] for k in ("tier:tier1", "tier:tier2", "tier:r6"))
assert r7_rows == len(in_r7), f"ledger r7 rows {r7_rows} != train_r7.jsonl {len(in_r7)}"
print("ledger reconciles with train_r7.jsonl")
