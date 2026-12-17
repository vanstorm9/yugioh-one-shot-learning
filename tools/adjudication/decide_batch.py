"""Record one sheet's worth of verdicts, then route every one of them to its directory.

Usage: python3 -I decide_batch.py '[{"i":19,"verdict":"confirmed","accept_rule":"all","note":"..."}, ...]'

Card names come from the manifest by group index, never typed. Routing runs once per sheet
rather than once per group because rebuild_all re-links the whole r7 tree each time (~10s);
every group in the sheet is on disk in its bucket before the next sheet is read.
"""
import json, os, subprocess, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REVIEW = os.path.expanduser("~/data/yt_tournament/unlabelled_cards_review")
LOG = os.path.join(HERE, "decisions.jsonl")
VALID = ("confirmed", "confirmed_partial", "probable", "unmatched", "not_a_card", "relabel")

recs = json.loads(sys.argv[1])
# Optional "start-end" guard: when a batch comes back from a subagent, assert its group
# indices are exactly the contiguous block that agent was assigned. A misread index is
# in-range and silently labels a different card, so this is the only catchable form.
expect = sys.argv[2] if len(sys.argv) > 2 else None
rows = [json.loads(l) for l in open(os.path.join(REVIEW, "manifest.jsonl"))]
g = defaultdict(list)
for r in rows:
    g[r["top5"][0][0]].append(r)
order = sorted(g.items(), key=lambda kv: -len(kv[1]))

if expect:
    lo, hi = (int(x) for x in expect.split("-"))
    got = sorted(d["i"] for d in recs)
    assert got == list(range(lo, hi + 1)), \
        f"batch indices {got} are not the assigned block {lo}-{hi}"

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
        for k in ("negative_kind", "true_card_i"):
            if k in d:
                rec[k] = d[k]
        if d["verdict"] == "relabel":
            assert "true_card_i" in d, f"relabel needs true_card_i: {d}"
            rec["true_card"] = order[d["true_card_i"]][0]
        f.write(json.dumps(rec) + "\n")
        print(f"  [{i}] {card} n={len(rs)} -> {d['verdict']} ({rec['accept_rule']})")

subprocess.run([sys.executable, "-I", os.path.join(HERE, "rebuild_all.py"), LOG], check=True)
