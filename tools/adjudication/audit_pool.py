"""Reconstruct Houston groups, apply each accept_rule, and profile the crops that
actually landed in CONFIRMED. Writes h_pool.json for the sampler."""
import json
import os
import collections

H = os.path.expanduser("~/data/yt_tournament/houston")

rows = [json.loads(l) for l in open(os.path.join(H, "manifest.jsonl"))]
dec = {r["i"]: r for r in (json.loads(l) for l in open(os.path.join(H, "decisions_houston.jsonl")))}
gidx = json.load(open(os.path.join(H, "groups_index.json")))

by_pred = collections.defaultdict(list)
for r in rows:
    by_pred[r["top5"][0][0]].append(r)
order = [c for c, _ in sorted(by_pred.items(), key=lambda kv: -len(kv[1]))]

# verify our reconstruction matches the index the adjudicator used
bad = [g["i"] for g in gidx
       if g["card"] != order[g["i"]] or g["n"] != len(by_pred[order[g["i"]]])]
print(f"group reconstruction mismatches: {len(bad)}" + (f" -> {bad[:10]}" if bad else " (exact)"))


def accepted(d, crops):
    """Crops this verdict actually put in CONFIRMED."""
    v = d.get("verdict")
    if v == "confirmed":
        return crops
    if v != "confirmed_partial":
        return []
    rule = d.get("accept_rule") or "all"
    if rule == "all":
        return crops
    if rule == "none":
        return []
    if rule.startswith("sim>="):
        t = float(rule.split(">=")[1])
        return [c for c in crops if c["sim"] >= t]
    if rule.startswith("h>="):
        t = float(rule.split(">=")[1])
        return [c for c in crops if c["h"] >= t]
    raise SystemExit(f"unknown accept_rule {rule!r} on group {d['i']}")


pool, per_group = [], {}
for g in gidx:
    d = dec[g["i"]]
    crops = by_pred[order[g["i"]]]
    acc = accepted(d, crops)
    if not acc:
        continue
    per_group[g["i"]] = {
        "card": g["card"], "verdict": d["verdict"], "accept_rule": d.get("accept_rule"),
        "n_group": len(crops), "n_accepted": len(acc),
        "sim_hi": round(max(c["sim"] for c in acc), 4),
        "sim_lo": round(min(c["sim"] for c in acc), 4),
        "h_med": sorted(c["h"] for c in acc)[len(acc) // 2],
        "videos": sorted({c["id"] for c in acc}),
        "note": d.get("note", ""),
    }
    for c in acc:
        pool.append({"i": g["i"], "sim": c["sim"], "h": c["h"]})

print(f"groups contributing to CONFIRMED: {len(per_group)}")
print(f"crops in CONFIRMED (computed):    {len(pool)}")

BANDS = [("A <0.25", 0.0, 0.25), ("B 0.25-0.40", 0.25, 0.40),
         ("C 0.40-0.55", 0.40, 0.55), ("D >=0.55", 0.55, 10.0)]
print("\nband            crops   groups-with-any   share")
for nm, lo, hi in BANDS:
    cs = [c for c in pool if lo <= c["sim"] < hi]
    print(f"{nm:14s} {len(cs):7d} {len({c['i'] for c in cs}):12d} {100*len(cs)/len(pool):10.1f}%")

hs = sorted(c["h"] for c in pool)
print(f"\ncrop height: p10={hs[len(hs)//10]} median={hs[len(hs)//2]} p90={hs[9*len(hs)//10]}")
print(f"under 100px: {sum(1 for h in hs if h < 100)} ({100*sum(1 for h in hs if h<100)/len(hs):.1f}%)")
vc = collections.Counter(len(v["videos"]) for v in per_group.values())
print(f"groups by #videos: {sorted(vc.items())}")

json.dump({"order": order, "per_group": per_group,
           "pool": [[c["i"], c["sim"], c["h"]] for c in pool]},
          open("/Users/anthonyl/.claude/jobs/4a2748cc/tmp/h_pool.json", "w"))
print("\nwrote h_pool.json")
