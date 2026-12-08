#!/usr/bin/env python3
"""
Play seeded ocgcore duels and write what an overhead camera would have seen: one board snapshot per
still point, plus the exact engine events between snapshots, keyed by physical card instance.

  python test/duel-engine/replay_to_snapshots.py --seeds 1-30 --out /tmp/duels [--snap-on-faceup-entry]

Writes <out>/duel_<seed>.jsonl (one snapshot per line) and <out>/coverage.json. Every priority
prompt also checks the tracked board against the engine slot by slot; mismatches are counted in
coverage.json and should be 0.
"""
import argparse
import collections
import json
import os
import random
import struct

DECK, HAND, MZONE, SZONE, GRAVE, REMOVED, EXTRA, OVERLAY = 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80
PILES = (DECK, HAND, GRAVE, REMOVED, EXTRA)
ZONE_SLOTS = {MZONE: 7, SZONE: 8}  # mzone 5-6 = Extra Monster Zones; szone 5 = field, 0/4 double as pendulum
VISIBLE_SZONE = 6
FIELD = (MZONE, SZONE)
FACEUP, DEFENSE = 0x1 | 0x4, 0x4 | 0x8
R_RELEASE, R_SUMMON = 0x2, 0x10
SHUFFLE_SET_CARD, SWAP_GRAVE_DECK, SHUFFLE_HAND, SHUFFLE_EXTRA, SWAP = 36, 35, 33, 39, 55
QUERY_CODE, QUERY_POSITION, QUERY_OVERLAY_CARD, QUERY_END = 0x1, 0x2, 0x10000, 0x80000000


def fmt_loc(con, loc, seq):
    return f"P{con}.{({OVERLAY | MZONE: 'xyzmat'}).get(loc) or ocg.LOC.get(loc, hex(loc))}[{seq}]"


class Board:
    """Engine-order mirror of every card, so each physical card keeps one instance id."""

    def __init__(self, decks):
        self.code, self.next_id = {}, 0
        self.piles = {(p, l): [] for p in (0, 1) for l in PILES}  # entries: [iid, pos]
        self.zones = {(p, l): [None] * n for p in (0, 1) for l, n in ZONE_SLOTS.items()}
        self.mats = collections.defaultdict(list)  # xyz iid -> material iids
        for p, deck in enumerate(decks):
            for c in deck:  # OCG_DuelNewCard with seq 0 appends to the pile top
                self.piles[(p, EXTRA if ocg.is_extra(c) else DECK)].append([self.new(c), 0x8])

    def new(self, code):
        self.next_id += 1
        self.code[self.next_id] = code
        return self.next_id

    def at(self, con, loc, seq):
        if loc in ZONE_SLOTS:
            return self.zones[(con, loc)][seq]
        pile = self.piles[(con, loc)]
        return pile[seq] if seq < len(pile) else None

    def take(self, con, loc, seq, code):
        if loc in ZONE_SLOTS:
            e, self.zones[(con, loc)][seq] = self.zones[(con, loc)][seq], None
            return e
        pile = self.piles[(con, loc)]
        if not (seq < len(pile) and (code == 0 or self.code[pile[seq][0]] == code)):
            seq = next(i for i in range(len(pile) - 1, -1, -1) if self.code[pile[i][0]] == code)
        return pile.pop(seq)

    def put(self, con, loc, seq, e):
        if loc in ZONE_SLOTS:
            assert self.zones[(con, loc)][seq] is None, f"{fmt_loc(con, loc, seq)} already occupied"
            self.zones[(con, loc)][seq] = e
        else:
            self.piles[(con, loc)].insert(min(seq, len(self.piles[(con, loc)])), e)

    def where(self, iid):
        for (p, l), slots in self.zones.items():
            for s, e in enumerate(slots):
                if e and e[0] == iid:
                    return p, l, s

    def reorder(self, entries, codes):
        """Reassign entries to match engine codes; copies of one card are interchangeable here."""
        pool = list(entries)
        out = []
        for c in codes:
            k = next(i for i, e in enumerate(pool) if e and self.code[e[0]] == c)
            out.append(pool.pop(k))
        return out

    def view(self):
        """What the overhead camera sees: no hand contents, no face-down identities."""
        players = []
        for p in (0, 1):
            def slot(e):
                if e is None:
                    return None
                up = bool(e[1] & FACEUP)
                return dict(face_up=up, defense=bool(e[1] & DEFENSE), code=self.code[e[0]] if up else None,
                            materials=len(self.mats[e[0]]))
            gy, ban = self.piles[(p, GRAVE)], self.piles[(p, REMOVED)]
            players.append(dict(
                mzone=[slot(e) for e in self.zones[(p, MZONE)]],
                szone=[slot(e) for e in self.zones[(p, SZONE)][:VISIBLE_SZONE]],
                grave_top=self.code[gy[-1][0]] if gy else None, grave_count=len(gy),
                banished_top=self.code[ban[-1][0]] if ban and ban[-1][1] & FACEUP else None,
                banished_count=len(ban), hand_count=len(self.piles[(p, HAND)]),
                deck_count=len(self.piles[(p, DECK)]), extra_count=len(self.piles[(p, EXTRA)])))
        return players

    def truth(self):
        out = {}
        for (p, l), slots in self.zones.items():
            for s, e in enumerate(slots):
                if e:
                    out[fmt_loc(p, l, s)] = dict(inst=e[0], code=self.code[e[0]], materials=self.mats[e[0]][:])
        for p in (0, 1):
            for l, name in ((GRAVE, "grave_top"), (REMOVED, "banished_top")):
                if self.piles[(p, l)]:
                    out[f"P{p}.{name}"] = dict(inst=self.piles[(p, l)][-1][0])
            out[f"P{p}.grave"] = [self.code[e[0]] for e in self.piles[(p, GRAVE)]]
            out[f"P{p}.banished"] = [self.code[e[0]] for e in self.piles[(p, REMOVED)]]
        return out


def query_location(duel, con, loc, flags):
    info = ocg.QueryInfo(flags, con, loc, 0, 0)
    n = ocg.C.c_uint32()
    p = ocg.lib.OCG_DuelQueryLocation(duel, ocg.C.byref(n), ocg.C.byref(info))
    buf = bytes(p[:n.value])
    i, cards = 4, []
    while i < len(buf):
        size = struct.unpack_from("<H", buf, i)[0]
        if size == 0:
            cards.append(None)
            i += 2
            continue
        card = {}
        while True:
            size, flag = struct.unpack_from("<HI", buf, i)
            val = buf[i + 6:i + 2 + size]
            i += 2 + size
            if flag == QUERY_END:
                break
            if flag == QUERY_OVERLAY_CARD:
                card[flag] = list(struct.unpack_from(f"<{struct.unpack_from('<I', val)[0]}I", val, 4))
            else:
                card[flag] = int.from_bytes(val, "little")  # engine adds unrequested 1-byte flags
        cards.append(card)
    return cards


def engine_codes(duel, con, loc):
    return [c and c[QUERY_CODE] for c in query_location(duel, con, loc, QUERY_CODE)]


def check(board, duel):
    """List of differences between the tracked board and the engine's actual board."""
    bad = []
    for p in (0, 1):
        for loc in PILES + FIELD:
            flags = QUERY_CODE | QUERY_POSITION | (QUERY_OVERLAY_CARD if loc == MZONE else 0)
            eng = query_location(duel, p, loc, flags)
            ours = board.zones[(p, loc)] if loc in ZONE_SLOTS else board.piles[(p, loc)]
            if len(eng) != len(ours):
                bad.append(f"P{p} {ocg.LOC[loc]} size {len(ours)} vs engine {len(eng)}")
                continue
            for s, (e, o) in enumerate(zip(eng, ours)):
                mine = o and (board.code[o[0]], o[1], [board.code[m] for m in board.mats[o[0]]] if loc == MZONE else None)
                theirs = e and (e[QUERY_CODE], e[QUERY_POSITION], e.get(QUERY_OVERLAY_CARD))
                if loc in (DECK, HAND, EXTRA):  # hidden piles: position is irrelevant to the camera
                    mine, theirs = mine and mine[0], theirs and theirs[0]
                if mine != theirs:
                    bad.append(f"{fmt_loc(p, loc, s)} ours {mine} engine {theirs}")
    return bad


def run(seed, snap_on_faceup_entry, decks="classic"):
    rng = random.Random(seed)
    board = Board(ocg.DECKS[decks])
    duel = ocg.create_duel(seed, ocg.DECKS[decks])
    ocg.lib.OCG_StartDuel(duel)
    snaps, seg, released = [], [], []
    st = dict(turn=0, phase=0, pending_faceup=False, checks=0, mismatches=[], resync=set(), last_view=None)
    invisible, branches = collections.Counter(), collections.Counter()  # branches: rare tracker paths hit

    def snapshot(prompt):
        view, truth = board.view(), board.truth()
        if snaps:
            prev_view, prev_truth = snaps[-1]["board"], snaps[-1]["truth"]
            for k, t in truth.items():
                p, rest = k.split(".", 1)
                if not isinstance(t, dict):
                    continue
                if not rest.startswith(("mzone", "szone")):
                    continue
                kind, s = rest[:5], int(rest[6:-1])
                if s >= len(view[int(p[1])][kind]):
                    continue
                same_look = view[int(p[1])][kind][s] == prev_view[int(p[1])][kind][s]
                if same_look and k in prev_truth and prev_truth[k]["inst"] != t["inst"]:
                    invisible["same_slot_replacement"] += 1
        entered, transient = set(), set()
        for e in seg:
            if e["ev"] == "move" and e["to_loc"] in FIELD and e["from_loc"] not in FIELD:
                entered.add(e["inst"])
            elif e["ev"] == "move" and e["from_loc"] in FIELD and e["to_loc"] not in FIELD and e["inst"] in entered:
                transient.add(e["inst"])
        invisible["entered_and_left_between_snapshots"] += len(transient)
        invisible["tribute_set"] += sum(e["ev"] == "set" and bool(e.get("tributes")) for e in seg)
        snaps.append(dict(i=len(snaps), turn=st["turn"], phase=st["phase"], prompt=prompt, board=view,
                          truth=truth, events=seg[:]))
        seg.clear()
        st["pending_faceup"] = False

    def iid_at(loc4):
        e = board.at(*loc4[:3]) if loc4[1] in PILES + FIELD else None
        return e and e[0]

    def handle(t, body):
        r = ocg.R(body)
        if st["pending_faceup"] and t in (ocg.MSG["MOVE"], ocg.MSG["DRAW"], SWAP, ocg.MSG["POS_CHANGE"]):
            snapshot("faceup_entry")
        if t == ocg.MSG["MOVE"]:
            code = r.u("I"); frm = r.loc(); to = r.loc(); reason = r.u("I")
            branches["token_created"] += frm[1] == 0
            branches["left_play_to_nowhere"] += to[1] == 0
            branches["material_detached"] += bool(frm[1] & OVERLAY)
            branches["material_attached"] += bool(to[1] & OVERLAY)
            branches["control_move"] += frm[1] in FIELD and to[1] in FIELD and frm[0] != to[0]
            if frm[1] == 0:
                e = [board.new(code), to[3]]
            elif frm[1] & OVERLAY:
                xyz = board.at(frm[0], frm[1] & ~OVERLAY, frm[2])[0]
                e = [board.mats[xyz].pop(frm[3]), to[3]]
            else:
                e = board.take(frm[0], frm[1], frm[2], code)
            iid = e[0]
            if to[1] & OVERLAY:
                xyz = board.at(to[0], to[1] & ~OVERLAY, to[2])[0]
                board.mats[xyz].insert(to[3], iid)
            elif to[1]:
                e[1] = to[3]
                board.put(to[0], to[1], to[2], e)
            if reason & R_RELEASE and reason & R_SUMMON:
                released.append(iid)
            seg.append(dict(ev="move", inst=iid, code=board.code[iid], frm=fmt_loc(*frm[:3]), to=fmt_loc(*to[:3]),
                            from_loc=frm[1], to_loc=to[1], face_up=bool(to[3] & FACEUP),
                            reason=[v for k, v in ocg.REASON.items() if reason & k]))
            if snap_on_faceup_entry and to[1] in FIELD and frm[1] not in FIELD and to[3] & FACEUP:
                st["pending_faceup"] = True
        elif t == ocg.MSG["DRAW"]:
            p, n = r.u("B"), r.u("I")
            for _ in range(n):
                code, _pos = r.u("II")
                e = board.take(p, DECK, len(board.piles[(p, DECK)]) - 1, code)
                board.piles[(p, HAND)].append(e)
                seg.append(dict(ev="draw", inst=e[0], player=p))
        elif t == ocg.MSG["POS_CHANGE"]:
            code, con, loc, seq, prev, cur = r.u("IBBBBB")
            e = board.at(con, loc, seq)
            e[1] = cur
            seg.append(dict(ev="pos_change", inst=e[0], code=code, prev=prev, cur=cur))
        elif t in (ocg.MSG["SUMMONING"], ocg.MSG["SPSUMMONING"], ocg.MSG["FLIPSUMMONING"], ocg.MSG["SET"]):
            code = r.u("I"); at = r.loc()
            ev = {ocg.MSG["SUMMONING"]: "normal_summon", ocg.MSG["SPSUMMONING"]: "special_summon",
                  ocg.MSG["FLIPSUMMONING"]: "flip_summon", ocg.MSG["SET"]: "set"}[t]
            d = dict(ev=ev, inst=iid_at(at), code=code, at=fmt_loc(*at[:3]))
            if t == ocg.MSG["FLIPSUMMONING"]:  # the flip comes with no POS_CHANGE
                board.at(*at[:3])[1] = at[3]
            if t in (ocg.MSG["SUMMONING"], ocg.MSG["SET"]) and released:
                d["tributes"] = released[:]
                if t == ocg.MSG["SUMMONING"]:
                    d["ev"] = "tribute_summon"
                released.clear()
            seg.append(d)
        elif t == ocg.MSG["CHAINING"]:
            code = r.u("I"); at = r.loc(); r.u("BBI"); r.u("Q"); link = r.u("I")
            seg.append(dict(ev="chain", inst=iid_at(at), code=code, at=fmt_loc(*at[:3]), link=link))
        elif t == SWAP:
            branches["swap"] += 1
            c1, l1, c2, l2 = r.u("I"), r.loc(), r.u("I"), r.loc()
            e1, e2 = board.take(*l1[:3], c1), board.take(*l2[:3], c2)
            board.put(*l2[:3], e1)
            board.put(*l1[:3], e2)
            seg.append(dict(ev="swap", insts=[e1[0], e2[0]]))
        elif t in (SHUFFLE_HAND, SHUFFLE_EXTRA):
            p, n = r.u("B"), r.u("I")
            loc = HAND if t == SHUFFLE_HAND else EXTRA
            board.piles[(p, loc)][:n] = board.reorder(board.piles[(p, loc)][:n], r.u(f"{n}I") if n > 1 else [r.u("I")])
        elif t == SHUFFLE_SET_CARD:
            loc, n = r.u("BB")
            olds = [r.loc() for _ in range(n)]
            st["resync"].update((o[0], loc, o[2]) for o in olds)
            invisible["shuffle_set_card"] += 1
        elif t == SWAP_GRAVE_DECK:
            p = r.u("B")
            st["resync"].add((p, GRAVE))
            invisible["swap_grave_deck"] += 1
        elif t == ocg.MSG["NEW_TURN"]:
            st["turn"] += 1
        elif t == ocg.MSG["NEW_PHASE"]:
            st["phase"] = r.u("H")

    def resync():
        """Messages without per-card destinations: realign those locations from the engine by code."""
        zone_slots = collections.defaultdict(list)
        for key in st["resync"]:
            if len(key) == 3:
                zone_slots[key[:2]].append(key[2])
        for (p, loc), seqs in zone_slots.items():  # only the shuffled slots, matched on code and position
            eng = query_location(duel, p, loc, QUERY_CODE | QUERY_POSITION)
            slots = board.zones[(p, loc)]
            pool = [slots[s] for s in seqs if slots[s]]
            for s in seqs:
                want = eng[s] and (eng[s][QUERY_CODE], eng[s][QUERY_POSITION])
                k = want and next(i for i, e in enumerate(pool) if (board.code[e[0]], e[1]) == want)
                slots[s] = pool.pop(k) if want else None
        for p in {key[0] for key in st["resync"] if len(key) == 2}:  # SWAP_GRAVE_DECK
            group = [(p, l) for l in (DECK, GRAVE, EXTRA)]
            pool = [e for k in group for e in board.piles[k]]
            for k in group:
                board.piles[k] = board.reorder(pool, engine_codes(duel, *k))
                pool = [e for e in pool if all(e is not x for x in board.piles[k])]
        st["resync"].clear()

    last_select, retries = None, 0
    for _ in range(200000):
        status, msgs = ocg.process(duel)
        pending = None
        for t, body in msgs:
            if t == ocg.MSG["RETRY"]:
                retries += 1
                pending = last_select
                continue
            if t in ocg.SELECTS:
                pending = last_select = (t, body, 0 if pending is None or pending[0] != t else pending[2])
                continue
            handle(t, body)
            if t == ocg.MSG["WIN"]:
                status = 0
        if st["resync"]:
            resync()
        if status == 0 or st["turn"] > 60:
            break
        if pending:
            t, body, attempt = pending
            if t in ocg.PRIORITY:
                st["checks"] += 1
                bad = check(board, duel)
                if bad:
                    st["mismatches"].append(dict(snapshot=len(snaps), turn=st["turn"], diffs=bad[:5]))
                if seg or not snaps or st["pending_faceup"]:
                    snapshot(ocg.NAME[t])
            resp = ocg.respond(t, body, rng, attempt + (retries % 50))
            last_select = (t, body, attempt + 1)
            ocg.lib.OCG_DuelSetResponse(duel, resp, len(resp))
    if seg:
        snapshot("end")
    ocg.lib.OCG_DestroyDuel(duel)
    counts = collections.Counter(e["ev"] for s in snaps for e in s["events"])
    return snaps, dict(seed=seed, turns=st["turn"], snapshots=len(snaps), events=dict(counts),
                       invisible=dict(invisible), branches=dict(branches), checks=st["checks"], mismatches=st["mismatches"])


def parse_seeds(s):
    lo, _, hi = s.partition("-")
    return range(int(lo), int(hi or lo) + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edopro", default=os.path.expanduser("~/tools/edopro"))
    ap.add_argument("--seeds", default="1-30", help="e.g. 1-30 or 7")
    ap.add_argument("--out", required=True)
    ap.add_argument("--decks", choices=("classic", "coverage"), default="classic")
    ap.add_argument("--snap-on-faceup-entry", action="store_true",
                    help="also snapshot after any face-up card enters the field (brackets real-table pauses)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    reports = []
    for seed in parse_seeds(a.seeds):
        snaps, rep = run(seed, a.snap_on_faceup_entry, a.decks)
        with open(os.path.join(a.out, f"duel_{seed}.jsonl"), "w") as f:
            for s in snaps:
                f.write(json.dumps(s) + "\n")
        reports.append(rep)
    total = dict(duels=len(reports), snapshots=sum(r["snapshots"] for r in reports),
                 checks=sum(r["checks"] for r in reports),
                 duels_with_mismatches=sum(bool(r["mismatches"]) for r in reports),
                 events=dict(sum((collections.Counter(r["events"]) for r in reports), collections.Counter())),
                 invisible=dict(sum((collections.Counter(r["invisible"]) for r in reports), collections.Counter())),
                 branches=dict(sum((collections.Counter(r["branches"]) for r in reports), collections.Counter())))
    json.dump(dict(total=total, per_duel=reports), open(os.path.join(a.out, "coverage.json"), "w"), indent=1)
    print(json.dumps(total, indent=1))
    print(f"script errors: {len(ocg.errors)}")


if __name__ == "__main__":
    import sys
    if "--edopro" in sys.argv:
        os.environ["EDOPRO"] = sys.argv[sys.argv.index("--edopro") + 1]
    import ocg
    main()
else:
    import ocg
