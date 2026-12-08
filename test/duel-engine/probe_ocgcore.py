#!/usr/bin/env python3
"""
Feasibility probe: drive EDOPro's ocgcore with a seeded random player and check that the
engine message stream carries what a replay->snapshot converter needs.

  python test/duel-engine/probe_ocgcore.py --edopro ~/tools/edopro [--seed 1] [--duels 1]

--edopro must contain core/build/libocgcore.dylib, scripts/ (ProjectIgnis/CardScripts)
and cdb/cards.cdb (ProjectIgnis/BabelCDB). ocgcore is AGPL-3.0: used here offline only.
"""
import argparse
import collections
import os
import random

ap = argparse.ArgumentParser()
ap.add_argument("--edopro", default=os.path.expanduser("~/tools/edopro"))
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--duels", type=int, default=1)
ap.add_argument("--print-turns", type=int, default=3, help="print the event log of the first N turns of duel 0")
a = ap.parse_args()

os.environ["EDOPRO"] = a.edopro
from ocg import *  # noqa: E402,F403


def run_duel(seed):
    rng = random.Random(seed)
    duel = create_duel(seed)
    lib.OCG_StartDuel(duel)
    events, segment, segments, retries, last_select, turn = [], [], [], 0, None, 0
    for _ in range(200000):
        status, msgs = process(duel)
        pending = None
        for t, body in msgs:
            if t == MSG["RETRY"]:
                retries += 1
                pending = last_select
                continue
            if t in SELECTS:
                pending = last_select = (t, body, 0 if pending is None or pending[0] != t else pending[2])
                continue
            d = parse_event(t, body)
            if d is not None:
                if t == MSG["NEW_TURN"]:
                    turn += 1
                e = dict(t=NAME[t], d=d, turn=turn)
                events.append(e)
                segment.append(e)
                if t == MSG["WIN"]:
                    status = 0
        if status == 0:
            break
        if pending:
            t, body, attempt = pending
            if segment and t in PRIORITY:
                segments.append(segment)
                segment = []
            resp = respond(t, body, rng, attempt + (retries % 50))
            last_select = (t, body, attempt + 1)
            lib.OCG_DuelSetResponse(duel, resp, len(resp))
        if turn > 60:
            break
    if segment:
        segments.append(segment)
    lib.OCG_DestroyDuel(duel)
    return events, segments, retries, turn


FIELD = (0x04, 0x08)
totals, transients, n_segments, winners = collections.Counter(), collections.Counter(), 0, []
tribute_ok = 0
for k in range(a.duels):
    events, segments, retries, turns = run_duel(a.seed + k)
    n_segments += len(segments)
    totals.update(e["t"] for e in events)
    win = [e for e in events if e["t"] == "WIN"]
    winners.append((win[0]["d"]["player"] if win else None, turns, retries))
    for seg in segments:
        moves = [e["d"] for e in seg if e["t"] == "MOVE"]
        entered = {m["code"] for m in moves if m["to"][1] in FIELD and m["frm"][1] not in FIELD}
        left = {m["code"] for m in moves if m["frm"][1] in FIELD and m["to"][1] not in FIELD}
        transients["cards entering+leaving field between two priority prompts"] += len(entered & left)
        released = [m for m in moves if m["reason"] & 0x2 and m["reason"] & 0x10]
        if released and any(e["t"] == "SUMMONING" for e in seg):
            tribute_ok += 1
    if k == 0:
        for e in events:
            if e["turn"] <= a.print_turns and e["t"] not in ("DRAW",):
                print(f"T{e['turn']:<2} {fmt(e)}")

print("\n== summary ==")
print(f"duels {a.duels}  (winner, turns, retries): {winners}")
print(f"event counts: {dict(totals)}")
print(f"priority-prompt segments: {n_segments}")
print(f"tribute summons seen as [release-moves + SUMMONING] in one segment: {tribute_ok}")
for k, v in transients.items():
    print(f"{k}: {v}")
print(f"script errors: {len(errors)}" + (f"  first: {errors[0][:200]}" if errors else ""))
