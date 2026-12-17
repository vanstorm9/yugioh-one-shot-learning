"""Record one sheet's worth of verdicts, then route every one of them to its directory.

Usage: python3 -I decide_batch.py '[{"i":19,"verdict":"confirmed","accept_rule":"all","note":"..."}, ...]'

Card names come from the manifest by group index, never typed. Routing runs once per sheet
rather than once per group because rebuild_all re-links the whole r7 tree each time (~10s);
every group in the sheet is on disk in its bucket before the next sheet is read.
"""
import json, os, subprocess, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("ADJ_ROOT") or os.path.expanduser("~/data/yt_tournament")
REVIEW = os.path.join(ROOT, "unlabelled_cards_review")
LOG = os.path.join(HERE, "decisions.jsonl")
VALID = ("confirmed", "confirmed_partial", "probable", "unmatched", "not_a_card")

recs = json.loads(sys.argv[1])
rows = [json.loads(l) for l in open(os.path.join(REVIEW, "manifest.jsonl"))]
g = defaultdict(list)
for r in rows:
    g[r["top5"][0][0]].append(r)
order = sorted(g.items(), key=lambda kv: -len(kv[1]))

done = {json.loads(l)["i"] for l in open(LOG)} if os.path.exists(LOG) else set()
with open(LOG, "a") as f:
    for d in recs:
        assert d["verdict"] in VALID, d
        i = d["i"]
        if i in done:
            print(f"  skip {i}: already recorded")
            continue
        card, rs = order[i]
        rec = {"i": i, "card": card, "n": len(rs), "verdict": d["verdict"],
               "accept_rule": d.get("accept_rule", "all"), "note": d["note"]}
        if "negative_kind" in d:
            rec["negative_kind"] = d["negative_kind"]
        f.write(json.dumps(rec) + "\n")
        print(f"  [{i}] {card} n={len(rs)} -> {d['verdict']} ({rec['accept_rule']})")

subprocess.run([sys.executable, "-I", os.path.join(HERE, "rebuild_all.py"), LOG], check=True)
