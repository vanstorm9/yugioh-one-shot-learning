#!/usr/bin/env python3
"""
Infer duel events from consecutive camera snapshots alone, and score them against the engine truth
that replay_to_snapshots.py wrote alongside.

  python test/duel-engine/resolve_snapshots.py /tmp/d_classic /tmp/d_coverage [--json out.json]

The resolver reads only each snapshot's `board` plus the card database (levels, token type); the
scorer reads `truth` and `events`. Events are (type, player, zone, slot, code-or-None).
"""
import argparse
import collections
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ocg  # noqa: E402

ZONES = ("mzone", "szone")
DEST = {0x10: "grave", 0x20: "banished", 0x01: "hand_or_deck", 0x02: "hand_or_deck", 0x40: "hand_or_deck", 0: "gone"}
SLOT_KEY = re.compile(r"P(\d)\.(mzone|szone)\[(\d+)\]$")
TYPE_TOKEN = 0x4000
SHUFFLERS = {int(f[1:-4]) for f in os.listdir(os.path.join(ocg.EDOPRO, "scripts", "official"))
             if f.startswith("c") and "ShuffleSetCard" in open(os.path.join(ocg.EDOPRO, "scripts", "official", f),
                                                                errors="replace").read()}


def enter_type(zone, sv):
    if zone == "mzone":
        return "summon" if sv["face_up"] else "set_monster"
    return "activate" if sv["face_up"] else "set_st"


def is_token(code):
    return code is not None and bool(ocg.rows.get(code, (0,) * 4)[3] & TYPE_TOKEN)


def tributes_needed(code):
    """0 if this face-up monster could not be a Tribute Summon, else how many tributes it takes."""
    r = ocg.rows.get(code)
    if not r or r[3] & (ocg.EXTRA_TYPES | TYPE_TOKEN) or not r[3] & 0x1:
        return 0
    level = r[6] & 0xff
    return 0 if level < 5 else 1 if level < 7 else 2


# ---------------------------------------------------------------- resolver (board views only)

class Resolver:
    def __init__(self, name_check=True):
        self.name_check = name_check
        self.piles = {(p, k): [] for p in (0, 1) for k in ("grave", "banished")}

    def step(self, prev, cur):
        events, flags = [], []
        enters, leaves, turned_down = [], [], []
        for p in (0, 1):
            for z in ZONES:
                for s, (a, b) in enumerate(zip(prev[p][z], cur[p][z])):
                    if a is None and b is None:
                        continue
                    if a is None:
                        enters.append((p, z, s, b))
                    elif b is None:
                        leaves.append((p, z, s, a))
                    elif a["face_up"] and b["face_up"] and a["code"] != b["code"]:
                        leaves.append((p, z, s, a))
                        enters.append((p, z, s, b))
                    elif not a["face_up"] and b["face_up"]:
                        events.append(("flip", p, z, s, b["code"]))
                    elif z == "mzone" and a["face_up"] and not b["face_up"]:
                        if any(a["code"] == cur[q]["grave_top"] != prev[q]["grave_top"] for q in (p, 1 - p)):
                            leaves.append((p, z, s, a))  # it is the new GY top, so it left: a Set replaced it
                            enters.append((p, z, s, b))
                        else:
                            turned_down.append((p, z, s, a))  # flipped face-down, or replaced: decided below
                    elif a["face_up"] != b["face_up"] or a["defense"] != b["defense"]:
                        events.append(("pos_change", p, z, s, None))
        for lv in list(leaves):  # the same face-up card leaving one side and arriving on the other
            match = next((en for en in enters if lv[3]["face_up"] and en[3]["face_up"] and en[0] != lv[0]
                          and en[1] == lv[1] and en[3]["code"] == lv[3]["code"]), None)
            if match:
                leaves.remove(lv)
                enters.remove(match)
                events.append(("control_change", lv[0], lv[1], lv[2], lv[3]["code"]))
        dest = self.assign_destinations(prev, cur, leaves, enters)
        for i in [i for i, d in enumerate(dest) if d == "hand_or_deck" and not leaves[i][3]["face_up"]]:
            p, z, s, a = leaves[i]
            hidden_gain = 0 if cur[p]["hand_count"] is None else \
                sum(cur[p][k] - prev[p][k] for k in ("hand_count", "deck_count", "extra_count"))
            match = next((en for en in enters if en[0] != p and en[1] == z and not en[3]["face_up"]
                          and en[3]["defense"] == a["defense"]), None)
            if match and hidden_gain <= 0:  # nothing went to hand/deck: it changed sides face-down
                enters.remove(match)
                dest[i] = "control_change"
        events += [("control_change",) + leaves[i][:3] + (None,) for i, d in enumerate(dest) if d == "control_change"]
        leaves, dest = [lv for lv, d in zip(leaves, dest) if d != "control_change"], [d for d in dest if d != "control_change"]
        to_pile = collections.Counter((lv[0], d) for lv, d in zip(leaves, dest) if d in ("grave", "banished"))
        for (p, z, s, a), d in zip(leaves, dest):
            code = a["code"] if a["face_up"] else None
            top = [cur[q][f"{d}_top"] for q in (p, 1 - p) if d in ("grave", "banished")
                   and cur[q][f"{d}_top"] != prev[q][f"{d}_top"]]
            if self.name_check and code is not None and to_pile[(p, d)] == 1 and top and code not in top:
                flags.append(("name_mismatch", p, z, s))  # its field name and its new pile top disagree
                continue
            events.append((f"leave_{d}", p, z, s, code))
        for k, e in enumerate(events):  # a "flip" to a Level 5+ plus an unexplained GY arrival: tributed in place
            if e[0] != "flip" or e[2] != "mzone" or not tributes_needed(e[4]) or self.unexplained_gy[e[1]] < 1:
                continue
            visible = sum(1 for (lp, lz, _, _), d in zip(leaves, dest) if lp == e[1] and lz == "mzone" and d == "grave")
            if tributes_needed(e[4]) - 1 <= visible:
                self.unexplained_gy[e[1]] -= 1
                events[k] = ("tribute_summon",) + e[1:]
                events.append(("leave_grave", e[1], e[2], e[3], None))
        for p, z, s, a in turned_down:
            if a["code"] in SHUFFLERS:  # its effect may have shuffled every face-down monster it controls
                flags += [("possible_shuffle", p, "mzone", t) for t, b in enumerate(cur[p]["mzone"])
                          if b and not b["face_up"]]
            elif self.unexplained_gy[p] >= 1:  # a card reached the GY unseen: maybe this one, replaced by a Set
                self.unexplained_gy[p] -= 1
                flags.append(("uncertain", p, z, s))
            else:
                events.append(("pos_change", p, z, s, None))
        for p, z, s, b in enters:
            kind = enter_type(z, b)
            mon_to_gy = sum(1 for (lp, lz, _, _), d in zip(leaves, dest) if lp == p and lz == "mzone" and d == "grave")
            if kind == "summon" and 0 < tributes_needed(b["code"]) <= mon_to_gy:
                kind = "tribute_summon"
            if kind == "set_monster" and mon_to_gy:
                flags.append(("possible_tribute_set", p, z, s))
            events.append((kind, p, z, s, b["code"]))
        self.update_piles(prev, cur, leaves, dest, enters)
        return events, flags

    def assign_destinations(self, prev, cur, leaves, enters):
        budget = {}
        for p in (0, 1):
            if cur[p]["grave_count"] is None:  # camera only: a pile can take cards only if its top changed
                budget[(p, "grave")] = 99 * (cur[p]["grave_top"] != prev[p]["grave_top"])
                budget[(p, "banished")] = 99 * (cur[p]["banished_top"] != prev[p]["banished_top"])
            else:
                budget[(p, "grave")] = cur[p]["grave_count"] - prev[p]["grave_count"]
                budget[(p, "banished")] = cur[p]["banished_count"] - prev[p]["banished_count"]
            revived = [en for en in enters if en[3]["face_up"] and en[3]["code"] in self.piles[(p, "grave")]]
            budget[(p, "grave")] += len(revived)  # a card left the GY, so the count understates arrivals
            budget[(p, "overlay")] = sum(b["materials"] for b in cur[p]["mzone"] if b) - \
                sum(a["materials"] for a in prev[p]["mzone"] if a)
        out = [None] * len(leaves)
        order = sorted(range(len(leaves)), key=lambda i: not leaves[i][3]["face_up"])  # known codes first
        for i in order:
            p, z, s, a = leaves[i]
            code = a["code"] if a["face_up"] else None
            if is_token(code):
                out[i] = "gone"
                continue
            prefs = ["overlay", "grave", "banished"] if z == "mzone" else ["grave", "banished"]
            for q in (p, 1 - p):  # cards go to their owner's pile, which may be the other side
                if code is not None and code == cur[q]["grave_top"] != prev[q]["grave_top"]:  # it is the new top
                    out[i] = "grave"
                elif code is not None and code == cur[q]["banished_top"] != prev[q]["banished_top"]:
                    out[i] = "banished"
                if out[i]:
                    budget[(q, out[i])] -= 1
                    break
            if out[i]:
                continue
            for d in prefs:
                q = next((q for q in (p, 1 - p) if budget[(q, d)] > 0), None)
                if q is not None:
                    out[i] = d
                    budget[(q, d)] -= 1
                    break
            out[i] = out[i] or "hand_or_deck"
        self.unexplained_gy = {p: budget[(p, "grave")] for p in (0, 1)}
        for p in (0, 1):
            if cur[p]["grave_count"] is None:  # a new top that no leaving card accounts for
                known = {lv[3]["code"] for lv, d in zip(leaves, out) if d == "grave"}
                self.unexplained_gy[p] = int(cur[p]["grave_top"] != prev[p]["grave_top"] and
                                             cur[p]["grave_top"] not in known)
        return out

    def update_piles(self, prev, cur, leaves, dest, enters):
        for p in (0, 1):
            for k in ("grave", "banished"):
                pile = self.piles[(p, k)]
                incoming = [a["code"] if a["face_up"] else None
                            for (lp, _, _, a), d in zip(leaves, dest) if d == k and lp == p]
                target = cur[p][f"{k}_count"]
                if target is None:  # no counts: nothing leaves a pile unseen; an unexplained new top arrived
                    top = cur[p][f"{k}_top"]
                    unseen = top is not None and top != prev[p][f"{k}_top"] and top not in incoming
                    target = len(pile) + len(incoming) + unseen - sum(
                        1 for en in enters if en[3]["face_up"] and en[3]["code"] in pile)
                leaving = len(pile) + len(incoming) - target
                for b in (en[3] for en in enters if en[3]["face_up"]):
                    if leaving > 0 and b["code"] in pile:
                        pile.remove(b["code"])
                        leaving -= 1
                while leaving > 0 and pile:
                    pile.pop()
                    leaving -= 1
                pile.extend(incoming)
                pile.extend([None] * (target - len(pile)))  # arrived from hand/deck, unseen except the top
                top = cur[p][f"{k}_top"]
                if pile and top is not None and pile[-1] != top:
                    new = len(pile) - (prev[p][f"{k}_count"] if prev[p][f"{k}_count"] is not None else len(pile) - 1)
                    tail = range(len(pile) - 1, max(-1, len(pile) - 1 - max(new, 1)), -1)
                    j = next((j for j in tail if pile[j] == top), next((j for j in tail if pile[j] is None), None))
                    if j is None:
                        pile[-1] = top
                    else:
                        pile.pop(j)
                        pile.append(top)


# ---------------------------------------------------------------- truth in the same vocabulary

def field_truth(snap):
    out = {}
    for k, t in snap["truth"].items():
        m = SLOT_KEY.match(k)
        if m and int(m[3]) < len(snap["board"][int(m[1])][m[2]]):
            out[t["inst"]] = (int(m[1]), m[2], int(m[3]))
    return out


def truth_step(prev, cur):
    pf, cf = field_truth(prev), field_truth(cur)
    view = lambda snap, loc: snap["board"][loc[0]][loc[1]][loc[2]]
    last_move = {e["inst"]: e for e in cur["events"] if e["ev"] == "move"}
    left_field = {}
    for e in cur["events"]:
        if e["ev"] == "move" and e["from_loc"] in (0x04, 0x08) and e["to_loc"] not in (0x04, 0x08):
            left_field.setdefault(e["inst"], e)
    tribs = {e["inst"] for e in cur["events"] if e["ev"] == "tribute_summon"}
    prev_at, cur_at = {v: k for k, v in pf.items()}, {v: k for k, v in cf.items()}
    same_look = {loc for loc in set(prev_at) & set(cur_at)
                 if prev_at[loc] != cur_at[loc] and view(prev, loc) == view(cur, loc)}
    events, invisible = [], []
    returned = {i for i in set(pf) & set(cf) if i in left_field}  # left the field and came back
    for inst in returned:
        if pf[inst] == cf[inst] and view(prev, pf[inst]) == view(cur, cf[inst]):
            invisible.append(("left_and_returned",) + pf[inst])
    for inst, loc in cf.items():
        if inst in pf and inst not in returned:
            continue
        if inst in returned and pf[inst] == loc and view(prev, loc) == view(cur, loc):
            continue
        if loc in same_look:
            invisible.append(("same_slot_replacement",) + loc)
            continue
        sv = view(cur, loc)
        kind = "tribute_summon" if inst in tribs else enter_type(loc[1], sv)
        events.append((kind,) + loc + (sv["code"],))
    for inst, loc in pf.items():
        if (inst in cf and inst not in returned) or loc in same_look:
            continue
        if inst in returned and cf[inst] == loc and view(prev, loc) == view(cur, loc):
            continue
        m = left_field[inst] if inst in returned else last_move[inst]
        d = "overlay" if m["to_loc"] & 0x80 else DEST.get(m["to_loc"], "hand_or_deck")
        events.append((f"leave_{d}",) + loc + (view(prev, loc)["code"],))
    for inst in set(pf) & set(cf) - returned:
        a, b = view(prev, pf[inst]), view(cur, cf[inst])
        if pf[inst] != cf[inst]:
            if pf[inst][0] != cf[inst][0]:
                events.append(("control_change",) + pf[inst] + (a["code"],))
            elif not b["face_up"]:  # Wandering Mummy-style: flipped face-down, then shuffled
                invisible.append(("face_down_shuffle",) + pf[inst])
            else:
                events.append(("move_zone",) + pf[inst] + (a["code"],))
        elif not a["face_up"] and b["face_up"]:
            events.append(("flip",) + cf[inst] + (b["code"],))
        elif a["face_up"] != b["face_up"] or a["defense"] != b["defense"]:
            events.append(("pos_change",) + cf[inst] + (None,))
    for e in cur["events"]:
        if e["ev"] == "set" and e.get("tributes") and e["inst"] in cf:
            invisible.append(("tribute_set",) + cf[e["inst"]])
    return events, invisible


# ---------------------------------------------------------------- scoring

def score_duel(snaps, per_type, inv, flag_stats, board_acc):
    res = Resolver()
    first_of_turn = set()
    for prev, cur in zip(snaps, snaps[1:]):
        pred, flags = res.step(prev["board"], cur["board"])
        truth, invisible = truth_step(prev, cur)
        inv_slots = {i[1:] for i in invisible}
        unscored = {i[1:] for i in invisible if i[0] != "tribute_set"}  # tribute Sets keep their visible Set event
        flag_slots = {f[1:] for f in flags}  # handed to the player's confirm prompt, so neither right nor wrong
        pred_c = collections.Counter(e for e in pred if e[1:4] not in unscored | flag_slots)
        truth_c = collections.Counter(e for e in truth if e[1:4] not in flag_slots)
        for e in truth:
            if e[1:4] in flag_slots:
                per_type[e[0]]["deferred"] += 1
        for e in set(pred_c) | set(truth_c):
            tp = min(pred_c[e], truth_c[e])
            per_type[e[0]]["tp"] += tp
            per_type[e[0]]["fp"] += pred_c[e] - tp
            per_type[e[0]]["fn"] += truth_c[e] - tp
        for kind, *loc in invisible:
            loc = tuple(loc)
            if loc in flag_slots:
                inv[kind]["flagged"] += 1
            elif any(e[1:4] == loc and not (kind == "tribute_set" and e[0] == "set_monster") for e in pred):
                # a plain Set at a tribute Set is right, just missing the tribute link: that is "missed"
                inv[kind]["wrongly_named"] += 1
            else:
                inv[kind]["missed"] += 1
        flag_stats["flags"] += len(flags)
        flag_stats["false_flags"] += len(flag_slots - inv_slots - {e[1:4] for e in truth})
        flag_stats["prompts"] += len({f[1] for f in flags})
        if cur["turn"] not in first_of_turn:
            first_of_turn.add(cur["turn"])
            bucket = "turns 1-10" if cur["turn"] <= 10 else "turns 11-20" if cur["turn"] <= 20 else "turns 21+"
            for p in (0, 1):
                for k in ("grave", "banished"):
                    want = collections.Counter(cur["truth"][f"P{p}.{k}"])
                    got = collections.Counter(c for c in res.piles[(p, k)] if c is not None)
                    n = sum(want.values())
                    right = sum((want & got).values())
                    board_acc[bucket]["cards"] += n
                    board_acc[bucket]["right"] += right
                    board_acc[bucket]["piles"] += 1
                    board_acc[bucket]["piles_exact"] += want == got and len(res.piles[(p, k)]) == n
    flag_stats["duels"] += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", help="replay_to_snapshots.py output dirs")
    ap.add_argument("--json")
    a = ap.parse_args()
    report = {}
    for d in a.dirs:
        per_type = collections.defaultdict(collections.Counter)
        inv = collections.defaultdict(collections.Counter)
        flag_stats, board_acc = collections.Counter(), collections.defaultdict(collections.Counter)
        for f in sorted(glob.glob(os.path.join(d, "duel_*.jsonl"))):
            score_duel([json.loads(line) for line in open(f)], per_type, inv, flag_stats, board_acc)
        report[d] = dict(per_type={k: dict(v) for k, v in per_type.items()}, invisible={k: dict(v) for k, v in inv.items()},
                         flags=dict(flag_stats), board={k: dict(v) for k, v in sorted(board_acc.items())})
        print(f"\n=== {d}")
        print(f"{'event':<22}{'truth':>7}{'pred':>7}{'prec':>7}{'recall':>8}{'deferred':>10}")
        for k, v in sorted(per_type.items(), key=lambda kv: -(kv[1]["tp"] + kv[1]["fn"] + kv[1]["deferred"])):
            t, pr = v["tp"] + v["fn"], v["tp"] + v["fp"]
            print(f"{k:<22}{t:>7}{pr:>7}{v['tp'] / pr if pr else float('nan'):>7.3f}"
                  f"{v['tp'] / t if t else float('nan'):>8.3f}{v['deferred']:>10}")
        print("invisible (flagged / missed / wrongly named):")
        for k, v in inv.items():
            print(f"  {k:<24}{v['flagged']:>6}{v['missed']:>7}{v['wrongly_named']:>7}")
        print(f"flags raised {flag_stats['flags']}, on a slot where nothing happened {flag_stats['false_flags']}; "
              f"confirm prompts per duel {flag_stats['prompts'] / max(flag_stats['duels'], 1):.2f}")
        print("GY+banished contents at turn start (cards right / cards; piles exactly right):")
        for k, v in sorted(board_acc.items()):
            print(f"  {k:<12}{v['right'] / max(v['cards'], 1):>7.3f}  ({v['right']}/{v['cards']}; "
                  f"{v['piles_exact']}/{v['piles']} piles exact)")
    if a.json:
        json.dump(report, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
