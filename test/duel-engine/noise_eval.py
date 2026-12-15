#!/usr/bin/env python3
"""
Score the snapshot-diff resolver on camera-like noisy boards.

  python test/duel-engine/noise_eval.py /tmp/ho_classic [--misread 0.05] [--occlude 0.1] [--drop 0.1]
         [--counts exact|none] [--confirm-below 0.7]

Noise, per kept snapshot: each face-up read (field slots, GY/banished top) is misread with probability
--misread, as a decklist card drawn by visual similarity under our recognizer (whitened LoRA gallery
embeddings, as recognize.py uses); each field zone is covered with probability --occlude; each
snapshot after the first is dropped with probability --drop. --counts none hides pile counts, which an
overhead camera cannot read. A tracker votes on each card's identity across snapshots and carries
covered zones forward; at every turn start the players confirm cards whose vote confidence is below
--confirm-below, plus every flagged slot.
"""
import argparse
import collections
import copy
import glob
import json
import os

import numpy as np

import resolve_snapshots as rs

ocg = rs.ocg
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
COUNT_KEYS = ("grave_count", "banished_count", "hand_count", "deck_count", "extra_count")
TAU = 0.05  # softmax temperature over whitened similarity: misreads favour the closest lookalikes


def confusion_table(codes):
    """{code: (candidate codes, probabilities)} among `codes`, from recognizer gallery similarity."""
    meta = json.load(open(os.path.join(ROOT, "savedModels/dino_meta_lora.json")))
    X = np.load(os.path.join(ROOT, "savedModels/dino_index_lora.faiss.npy"))
    fit = X[np.random.default_rng(0).choice(len(X), 40000, replace=False)]  # same fit as recognize.py
    mu = fit.mean(0, dtype=np.float64)
    val, U = np.linalg.eigh(np.cov((fit - mu).T))
    W = (U / np.sqrt(val + 1e-6)).astype(np.float32)
    rows = collections.defaultdict(list)
    for i, m in enumerate(meta):
        c = int(m["card_name"].rsplit("-", 1)[1])
        c = (ocg.rows[c][1] or c) if c in ocg.rows else c  # alternate-art passcodes map to the base card
        if c in codes:
            rows[c].append(i)
    missing = set(codes) - set(rows)
    assert not missing, f"no gallery art for {sorted(missing)}"
    cs = sorted(rows)
    M = []
    for c in cs:
        y = (X[rows[c]] - mu) @ W
        y = (y / np.linalg.norm(y, axis=1, keepdims=True)).mean(0)
        M.append(y / np.linalg.norm(y))
    S = np.stack(M) @ np.stack(M).T
    table = {}
    for i, c in enumerate(cs):
        others = [j for j in range(len(cs)) if j != i]
        w = np.exp(S[i, others] / TAU)
        table[c] = ([cs[j] for j in others], w / w.sum())
    return table


def add_noise(snaps, rng, table, a):
    """Noisy camera boards. --sticky: a misread card is misread the same way in every snapshot.
    --cover-run L: a covered zone stays covered for L snapshots on average (same overall rate)."""
    kept = []
    for k, s in enumerate(snaps):
        if kept and k < len(snaps) - 1 and rng.random() < a.drop:
            snaps[k + 1] = dict(snaps[k + 1], events=s["events"] + snaps[k + 1]["events"])
            continue
        kept.append(s)
    sticky, covered = {}, collections.defaultdict(bool)
    p_end = 1 / a.cover_run
    p_start = a.occlude * p_end / (1 - a.occlude) if a.occlude < 1 else 1

    def read(code, inst, area):
        if a.sticky_split:  # the repeated misread differs between the field and a pile (lighting, angle)
            inst = (inst, area)
        if code is None:
            return None
        if a.sticky:
            if inst not in sticky:
                sticky[inst] = table[code][0][rng.choice(len(table[code][0]), p=table[code][1])] \
                    if rng.random() < a.misread else code
            return sticky[inst]
        return code if rng.random() >= a.misread else table[code][0][rng.choice(len(table[code][0]), p=table[code][1])]

    noisy = []
    for s in kept:
        board, truth = copy.deepcopy(s["board"]), s["truth"]
        for p, pl in enumerate(board):
            for z in rs.ZONES:
                for i, slot in enumerate(pl[z]):
                    key = (p, z, i)
                    if a.cover_run <= 1:
                        covered[key] = rng.random() < a.occlude
                    else:
                        covered[key] = rng.random() >= p_end if covered[key] else rng.random() < p_start
                    if covered[key]:
                        pl[z][i] = "occluded"
                    elif slot and slot["face_up"]:
                        slot["code"] = read(slot["code"], truth[f"P{p}.{z}[{i}]"]["inst"], "field")
            for top in ("grave_top", "banished_top"):
                pl[top] = read(pl[top], truth.get(f"P{p}.{top}", {}).get("inst"), "pile")
            if a.counts == "none":
                for key in COUNT_KEYS:
                    pl[key] = None
        noisy.append(board)
    return kept, noisy


class Tracker:
    """Belief board from noisy reads: covered zones keep their last state, identities are voted."""

    def __init__(self, first):
        self.belief = copy.deepcopy(first)
        self.votes = {}
        for p in (0, 1):
            for z in rs.ZONES:
                for i, slot in enumerate(first[p][z]):
                    if slot == "occluded":
                        self.belief[p][z][i] = None
                    self._reset((p, z, i), self.belief[p][z][i])

    def _reset(self, key, slot):
        self.votes[key] = collections.Counter([slot["code"]] if slot and slot["face_up"] else [])

    def confidence(self, key):
        v = self.votes[key]
        n = sum(v.values())
        return 1.0 if not n else (v.most_common(1)[0][1] + 1) / (n + 2)

    def update(self, obs):
        prev = self.belief
        new = copy.deepcopy(obs)
        for p in (0, 1):
            for z in rs.ZONES:
                for i, o in enumerate(obs[p][z]):
                    key, b = (p, z, i), prev[p][z][i]
                    if o == "occluded":
                        new[p][z][i] = copy.deepcopy(b)
                    elif o and b and o["face_up"] and b["face_up"] and o["defense"] == b["defense"] \
                            and o["materials"] == b["materials"] and o["code"] != b["code"]:
                        left = any(b["code"] == obs[q][t] != prev[q][t] for q in (0, 1)
                                   for t in ("grave_top", "banished_top"))
                        if left:  # the old card is the new top of a pile: a real replacement
                            self._reset(key, o)
                        else:  # same card read differently: vote
                            self.votes[key][o["code"]] += 1
                            o = dict(o, code=self.votes[key].most_common(1)[0][0])
                            new[p][z][i] = o
                    elif o and b and o["face_up"] and b["face_up"] and o["code"] == b["code"]:
                        self.votes[key][o["code"]] += 1
                    elif o != b:
                        self._reset(key, o)
        self.belief = new
        return prev, new

    def confirm(self, key, true_slot):
        p, z, i = key
        self.belief[p][z][i] = copy.deepcopy(true_slot)
        self.votes[key] = collections.Counter({true_slot["code"]: 99} if true_slot and true_slot["face_up"] else {})


def match(preds, truths, window):
    """True positives when a predicted event equals a true one at most `window` snapshot pairs away."""
    free = collections.defaultdict(list)
    for k, e in truths:
        free[e].append(k)
    tp = 0
    for k, e in preds:
        near = [t for t in free[e] if abs(t - k) <= window]
        if near:
            free[e].remove(min(near, key=lambda t: abs(t - k)))
            tp += 1
    return tp


def eval_duel(snaps, rng, table, a, stats):
    kept, noisy = add_noise(snaps, rng, table, a)
    tracker, res = Tracker(noisy[0]), rs.Resolver(name_check=a.name_check)
    seen_turns, pending_flags = set(), set()
    preds, truths, flag_log = [], [], collections.defaultdict(list)
    for k in range(1, len(kept)):
        prev_clean, cur_clean = kept[k - 1], kept[k]
        # Deep: tracker.update increments these Counters in place, so a shallow dict()
        # snapshots the post-update tallies and relabels a departing card with the
        # arriving read instead of its own majority.
        votes_before = {key: v.copy() for key, v in tracker.votes.items()}
        prev_b, cur_b = tracker.update(noisy[k])
        pred, flags = res.step(prev_b, cur_b)
        if a.covered_guard:  # a zone covered in either snapshot has more than one explanation: ask
            covered = {(p, z, i) for board in (noisy[k - 1], noisy[k]) for p in (0, 1) for z in rs.ZONES
                       for i, o in enumerate(board[p][z]) if o == "occluded"}
            flags += [("covered",) + e[1:4] for e in pred if e[1:4] in covered]
            pred = [e for e in pred if e[1:4] not in covered]
        truth, invisible = rs.truth_step(prev_clean, cur_clean)
        pending_flags |= {f[1:] for f in flags}
        for f in flags:
            flag_log[f[1:]].append(k)
        flag_slots = {f[1:] for f in flags}
        unscored = {i[1:] for i in invisible if i[0] != "tribute_set"} | flag_slots
        for e in pred:
            if e[1:4] not in unscored:  # relabel later with the card's majority read over its whole stay
                stay = (votes_before if e[0].startswith("leave") or e[0] == "control_change" else tracker.votes)
                preds.append((k, e, stay.get(e[1:4])))
        truths += [(k, e) for e in truth if e[1:4] not in flag_slots]
        stats["deferred"] += sum(e[1:4] in flag_slots for e in truth)  # the player confirms these at turn start
        for kind, *loc in invisible:
            stats["invisible_wrongly_named"] += tuple(loc) not in flag_slots and any(
                e[1:4] == tuple(loc) and not (kind == "tribute_set" and e[0] == "set_monster") for e in pred)
        if cur_clean["turn"] not in seen_turns:
            for p in (0, 1):  # measured before this turn's confirms, like the field
                for pile in ("grave", "banished"):
                    true_pile = cur_clean["truth"][f"P{p}.{pile}"]
                    want = collections.Counter(true_pile)
                    got = collections.Counter(c for c in res.piles[(p, pile)] if c is not None)
                    stats["pile_cards"] += max(sum(want.values()), sum(got.values()))  # extra cards cost too
                    stats["pile_right"] += sum((want & got).values())
                    if a.confirm_piles and None in res.piles[(p, pile)]:  # resolver-side signal only
                        stats["prompts"] += 1
                        res.piles[(p, pile)] = list(true_pile)
        if cur_clean["turn"] in seen_turns:
            continue
        seen_turns.add(cur_clean["turn"])
        bucket = "turns 1-10" if cur_clean["turn"] <= 10 else "turns 11-20" if cur_clean["turn"] <= 20 else "turns 21+"
        for p in (0, 1):  # board accuracy is measured before this turn's confirms
            for z in rs.ZONES:
                for i, t in enumerate(cur_clean["board"][p][z]):
                    b = tracker.belief[p][z][i]
                    if t is None and b is None:
                        continue
                    stats[f"slots {bucket}"] += 1
                    stats[f"right {bucket}"] += t == b
                    if (p, z, i) in pending_flags or (b and tracker.confidence((p, z, i)) < a.confirm_below):
                        stats["prompts"] += 1
                        tracker.confirm((p, z, i), t)
        pending_flags.clear()
    for name, events in (("first_read", [(k, e) for k, e, _ in preds]),
                         ("relabelled", [(k, e if e[4] is None or not v else e[:4] + (v.most_common(1)[0][0],))
                                         for k, e, v in preds])):
        for window in (0, 2):
            tp = match(events, truths, window)
            stats[f"tp {name} w{window}"] += tp
            stats[f"pred {name} w{window}"] += len(events)
            stats[f"truth {name} w{window}"] += len(truths)
    # After confirmation: a missed event is recovered if the player was prompted about its zone soon after.
    events = [(k, e if e[4] is None or not v else e[:4] + (v.most_common(1)[0][0],)) for k, e, v in preds]
    free = collections.defaultdict(list)
    for k, e in events:
        free[e].append(k)
    used = set()  # one "what happened here?" answer fills in at most one missed event
    for k, e in truths:
        near = [t for t in free[e] if abs(t - k) <= 2]
        if near:
            free[e].remove(min(near, key=lambda t: abs(t - k)))
            continue
        later = [t for t in flag_log[e[1:4]] if t >= k]
        gap = min(later) - k if later else None
        stats[f"gap {'none' if gap is None else gap if gap <= 2 else '3-8' if gap <= 8 else '>8'}"] += 1
        usable = [t for t in later if t - k <= 2 and (e[1:4], t) not in used]
        if usable:
            used.add((e[1:4], usable[0]))
            stats["recovered"] += 1
    stats["duels"] += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--misread", type=float, default=0.0)
    ap.add_argument("--occlude", type=float, default=0.0)
    ap.add_argument("--drop", type=float, default=0.0)
    ap.add_argument("--counts", choices=("exact", "none"), default="exact")
    ap.add_argument("--confirm-below", type=float, default=0.0, help="confirm cards below this vote confidence")
    ap.add_argument("--confirm-piles", action="store_true", help="players check a GY/banished pile the resolver is unsure of")
    ap.add_argument("--sticky", action="store_true", help="misreads repeat for the same card")
    ap.add_argument("--sticky-split", action="store_true", help="with --sticky: field and pile reads err independently")
    ap.add_argument("--cover-run", type=float, default=1.0, help="mean snapshots a covered zone stays covered")
    ap.add_argument("--no-name-check", dest="name_check", action="store_false")
    ap.add_argument("--no-covered-guard", dest="covered_guard", action="store_false")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    for d in a.dirs:
        files = sorted(glob.glob(os.path.join(d, "duel_*.jsonl")))
        duels = [[json.loads(line) for line in open(f)] for f in files]
        codes = {s["truth"][k]["code"] for duel in duels for s in duel for k in s["truth"] if rs.SLOT_KEY.match(k)}
        codes |= {c for duel in duels for s in duel for p in (0, 1) for k in ("grave", "banished")
                  for c in s["truth"][f"P{p}.{k}"]}
        table = confusion_table(codes)
        stats, rng = collections.Counter(), np.random.default_rng(a.seed)
        for duel in duels:
            eval_duel(duel, rng, table, a, stats)
        acc = {b: stats[f"right {b}"] / max(stats[f"slots {b}"], 1) for b in ("turns 1-10", "turns 11-20", "turns 21+")}
        field_right = sum(stats[f"right {b}"] for b in acc)
        field_n = sum(stats[f"slots {b}"] for b in acc)
        board = (field_right + stats["pile_right"]) / max(field_n + stats["pile_cards"], 1)
        events = {f"{n} w{w}": [round(stats[f"tp {n} w{w}"] / max(stats[f"pred {n} w{w}"], 1), 3),
                                round(stats[f"tp {n} w{w}"] / max(stats[f"truth {n} w{w}"], 1), 3)]
                  for n in ("first_read", "relabelled") for w in (0, 2)}
        print(json.dumps(dict(dir=d, misread=a.misread, occlude=a.occlude, drop=a.drop, counts=a.counts,
                              confirm_below=a.confirm_below, confirm_piles=a.confirm_piles,
                              board_accuracy=round(board, 3), events_precision_recall=events,
                              recall_after_confirm=round((stats["tp relabelled w2"] + stats["deferred"] + stats["recovered"]) /
                                                         max(stats["truth relabelled w2"] + stats["deferred"], 1), 3),
                              miss_to_prompt_gap={g: stats[f"gap {g}"] for g in ("0", "1", "2", "3-8", ">8", "none")},
                              sticky=a.sticky, sticky_split=a.sticky_split, name_check=a.name_check, cover_run=a.cover_run, covered_guard=a.covered_guard,
                              wrong_events_per_duel=round((stats["pred relabelled w2"] - stats["tp relabelled w2"])
                                                          / stats["duels"], 2),
                              invisible_wrongly_named=stats["invisible_wrongly_named"],
                              field_accuracy={k: round(v, 3) for k, v in acc.items()},
                              pile_accuracy=round(stats["pile_right"] / max(stats["pile_cards"], 1), 3),
                              prompts_per_duel=round(stats["prompts"] / stats["duels"], 2))))


if __name__ == "__main__":
    main()
