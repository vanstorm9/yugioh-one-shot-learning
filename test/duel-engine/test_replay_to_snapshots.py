#!/usr/bin/env python3
"""python test/duel-engine/test_replay_to_snapshots.py  (needs ocgcore at $EDOPRO, default ~/tools/edopro)"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay_to_snapshots as rs  # noqa: E402
import resolve_snapshots as resolve  # noqa: E402
import noise_eval  # noqa: E402

for seed in (1, 2, 3):
    snaps, rep = rs.run(seed, snap_on_faceup_entry=True)
    assert rep["checks"] > 100 and not rep["mismatches"], (seed, rep["mismatches"][:1])
    for s in snaps:
        for p in s["board"]:
            for slot in p["mzone"] + p["szone"]:
                assert slot is None or slot["face_up"] or slot["code"] is None, (seed, s["i"], slot)
    if seed == 3:  # Luster Dragon tributed for another copy of itself
        trib = [e for s in snaps for e in s["events"] if e["ev"] == "tribute_summon" and e["code"] == 70781052]
        assert trib and trib[0]["inst"] not in trib[0]["tributes"], trib
# Coverage decks: tokens, MSG_SWAP, control moves, Xyz materials and face-down shuffles among copies.
_, rep = rs.run(2, snap_on_faceup_entry=False, decks="coverage")
assert not rep["mismatches"], rep["mismatches"][:1]
hit = {k for k, v in rep["branches"].items() if v} | {k for k, v in rep["invisible"].items() if v}
assert {"token_created", "swap", "control_move", "material_attached", "material_detached",
        "shuffle_set_card"} <= hit, hit

# Resolver on perfect boards: cases that were once resolved wrongly must match the engine exactly.
cases = {1: [("leave_grave", 1, "szone", 2, 83764718),   # Monster Reborn's GY count looks unchanged
             ("tribute_summon", 1, "mzone", 4, 77585513)],  # face-down tribute, new monster in the same slot
         2: [("control_change", 0, "mzone", 1, None)]}      # Change of Heart on a face-down monster
for seed, wanted in cases.items():
    snaps, _ = rs.run(seed, snap_on_faceup_entry=False)
    r, found = resolve.Resolver(), set()
    for prev, cur in zip(snaps, snaps[1:]):
        pred, _ = r.step(prev["board"], cur["board"])
        truth, _ = resolve.truth_step(prev, cur)
        for w in wanted:
            if w in truth:
                assert sorted(pred) == sorted(truth), (seed, cur["i"], pred, truth)
                found.add(w)
    assert found == set(wanted), (seed, found)

# Tribute Set into the slot of a face-up monster looks like that monster turning face-down: flag, don't name.
snaps, _ = rs.run(9, snap_on_faceup_entry=False)
r, seen = resolve.Resolver(), 0
for prev, cur in zip(snaps, snaps[1:]):
    pred, flags = r.step(prev["board"], cur["board"])
    for kind, *loc in resolve.truth_step(prev, cur)[1]:
        if kind == "tribute_set":
            seen += 1
            assert tuple(loc) in {f[1:] for f in flags}, (cur["i"], loc, pred, flags)
            assert not any(e[1:4] == tuple(loc) and e[0] == "pos_change" for e in pred), (cur["i"], pred)
assert seen, "seed 9 should contain a tribute Set"

# With no noise, the tracker must pass boards through untouched: perfect field and every event found.
import argparse, collections, numpy as np  # noqa: E401,E402
snaps, _ = rs.run(1, snap_on_faceup_entry=False)
codes = {s["truth"][k]["code"] for s in snaps for k in s["truth"] if resolve.SLOT_KEY.match(k)}
codes |= {c for s in snaps for p in (0, 1) for k in ("grave", "banished") for c in s["truth"][f"P{p}.{k}"]}
cfg = argparse.Namespace(misread=0, occlude=0, drop=0, counts="exact", confirm_below=0, confirm_piles=False,
                         sticky=False, sticky_split=False, name_check=True, cover_run=1.0, covered_guard=True)
st = collections.Counter()
noise_eval.eval_duel(snaps, np.random.default_rng(0), noise_eval.confusion_table(codes), cfg, st)
assert st["tp first_read w0"] == st["truth first_read w0"] == st["pred first_read w0"] > 0, st
assert all(st[f"right {b}"] == st[f"slots {b}"] for b in ("turns 1-10", "turns 11-20", "turns 21+")), st
print("ok")
