"""
Shared ctypes plumbing for EDOPro's ocgcore (AGPL-3.0, used offline only): engine loading, a seeded
random player, and message parsing.

EDOPRO (env var, default ~/tools/edopro) must contain core/build/libocgcore.dylib,
scripts/ (ProjectIgnis/CardScripts) and cdb/cards.cdb (ProjectIgnis/BabelCDB).
"""
import ctypes as C
import os
import random
import sqlite3
import struct

EDOPRO = os.path.expanduser(os.environ.get("EDOPRO", "~/tools/edopro"))

MSG = dict(RETRY=1, HINT=2, WIN=5, SELECT_BATTLECMD=10, SELECT_IDLECMD=11, SELECT_EFFECTYN=12,
           SELECT_YESNO=13, SELECT_OPTION=14, SELECT_CARD=15, SELECT_CHAIN=16, SELECT_PLACE=18,
           SELECT_POSITION=19, SELECT_TRIBUTE=20, SORT_CHAIN=21, SELECT_COUNTER=22, SELECT_SUM=23,
           SELECT_DISFIELD=24, SORT_CARD=25, SELECT_UNSELECT_CARD=26, NEW_TURN=40, NEW_PHASE=41,
           MOVE=50, POS_CHANGE=53, SET=54, SUMMONING=60, SPSUMMONING=62, FLIPSUMMONING=64,
           CHAINING=70, CHAIN_SOLVED=73, CHAIN_NEGATED=75, DRAW=90, DAMAGE=91, ATTACK=110,
           ROCK_PAPER_SCISSORS=132, ANNOUNCE_RACE=140, ANNOUNCE_ATTRIB=141, ANNOUNCE_CARD=142,
           ANNOUNCE_NUMBER=143)
NAME = {v: k for k, v in MSG.items()}
PRIORITY = {MSG["SELECT_IDLECMD"], MSG["SELECT_BATTLECMD"], MSG["SELECT_CHAIN"]}
SELECTS = {v for k, v in MSG.items() if k.startswith(("SELECT_", "SORT_", "ANNOUNCE_")) or k == "ROCK_PAPER_SCISSORS"}
LOC = {0x01: "deck", 0x02: "hand", 0x04: "mzone", 0x08: "szone", 0x10: "grave", 0x20: "banished",
       0x40: "extra", 0x80: "xyzmat"}
REASON = {0x1: "destroy", 0x2: "release", 0x8: "material", 0x10: "summon", 0x20: "battle",
          0x40: "effect", 0x80: "cost", 0x400: "rule", 0x4000: "discard"}
DUEL_MODE_MR5 = 0x800 | 0x2000 | 0x4000 | 0x8000 | 0x20000

DECK_A = [89631139] * 3 + [70781052] * 2 + [69140098, 14898066, 97590747, 91152256, 5053103] * 3 + \
         [26202165, 83011277, 54652250, 40640057] * 2 + [83764718, 12580477, 53129443, 5318639, 44095762,
                                                          56120475, 4206964, 72302403]
DECK_B = [46986414] * 3 + [6368038] * 2 + [48305365, 50930991, 11091375, 15025844, 13039848] * 3 + \
         [65240384, 14531242, 31553716, 77585513] * 2 + [83764718, 66788016, 14087893, 60082869, 62279055,
                                                          53582587, 4031928, 79571449]


# Built to hit converter branches the classic decks never reach: tokens (Scapegoat, Ojama Trio),
# MSG_SWAP (Creature Swap), control moves (Owner's Seal, Brain Control), SHUFFLE_SET_CARD
# (Wandering Mummy, Morphing Jar #2) and Xyz materials (Utopia from Level 4s).
DECK_COVERAGE = [73915051, 31036355, 9720537, 42994702, 26082117, 25259669, 62476815, 65367484, 94656263] * 3 + \
                [87910978, 79106360, 29843091, 26202165, 5318639] * 2 + [4031928, 83764718, 5318639] + \
                [84013237] * 3
DECKS = dict(classic=(DECK_A, DECK_B), coverage=(DECK_COVERAGE, DECK_COVERAGE))
EXTRA_TYPES = 0x40 | 0x2000 | 0x800000 | 0x4000000  # fusion, synchro, xyz, link


class CardData(C.Structure):
    _fields_ = [("code", C.c_uint32), ("alias", C.c_uint32), ("setcodes", C.POINTER(C.c_uint16)),
                ("type", C.c_uint32), ("level", C.c_uint32), ("attribute", C.c_uint32), ("race", C.c_uint64),
                ("attack", C.c_int32), ("defense", C.c_int32), ("lscale", C.c_uint32), ("rscale", C.c_uint32),
                ("link_marker", C.c_uint32)]


class Player(C.Structure):
    _fields_ = [("startingLP", C.c_uint32), ("startingDrawCount", C.c_uint32), ("drawCountPerTurn", C.c_uint32)]


READER = C.CFUNCTYPE(None, C.c_void_p, C.c_uint32, C.POINTER(CardData))
READER_DONE = C.CFUNCTYPE(None, C.c_void_p, C.POINTER(CardData))
SCRIPT = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_void_p, C.c_char_p)
LOG = C.CFUNCTYPE(None, C.c_void_p, C.c_char_p, C.c_int)


class Options(C.Structure):
    _fields_ = [("seed", C.c_uint64 * 4), ("flags", C.c_uint64), ("team1", Player), ("team2", Player),
                ("cardReader", READER), ("payload1", C.c_void_p), ("scriptReader", SCRIPT),
                ("payload2", C.c_void_p), ("logHandler", LOG), ("payload3", C.c_void_p),
                ("cardReaderDone", READER_DONE), ("payload4", C.c_void_p), ("enableUnsafeLibraries", C.c_uint8)]


class NewCard(C.Structure):
    _fields_ = [("team", C.c_uint8), ("duelist", C.c_uint8), ("code", C.c_uint32), ("con", C.c_uint8),
                ("loc", C.c_uint32), ("seq", C.c_uint32), ("pos", C.c_uint32)]


class QueryInfo(C.Structure):
    _fields_ = [("flags", C.c_uint32), ("con", C.c_uint8), ("loc", C.c_uint32), ("seq", C.c_uint32),
                ("overlay_seq", C.c_uint32)]


lib = C.CDLL(os.path.join(EDOPRO, "core/build/libocgcore.dylib"))
lib.OCG_CreateDuel.argtypes = [C.POINTER(C.c_void_p), C.POINTER(Options)]
lib.OCG_DuelNewCard.argtypes = [C.c_void_p, C.POINTER(NewCard)]
lib.OCG_StartDuel.argtypes = [C.c_void_p]
lib.OCG_DuelProcess.argtypes = [C.c_void_p]
lib.OCG_DuelGetMessage.argtypes = [C.c_void_p, C.POINTER(C.c_uint32)]
lib.OCG_DuelGetMessage.restype = C.POINTER(C.c_uint8)
lib.OCG_DuelSetResponse.argtypes = [C.c_void_p, C.c_char_p, C.c_uint32]
lib.OCG_LoadScript.argtypes = [C.c_void_p, C.c_char_p, C.c_uint32, C.c_char_p]
lib.OCG_DestroyDuel.argtypes = [C.c_void_p]
lib.OCG_DuelQueryLocation.argtypes = [C.c_void_p, C.POINTER(C.c_uint32), C.POINTER(QueryInfo)]
lib.OCG_DuelQueryLocation.restype = C.POINTER(C.c_uint8)

db = sqlite3.connect(os.path.join(EDOPRO, "cdb/cards.cdb"))
names = dict(db.execute("select id, name from texts"))
rows = {r[0]: r for r in db.execute("select id, alias, setcode, type, atk, def, level, race, attribute from datas")}
_keep = []


@READER
def card_reader(_, code, out):
    r = rows.get(code)
    d = out.contents
    d.code = code
    if not r:
        return
    _, alias, setcode, typ, atk, df, level, race, attr = r
    sc = [(setcode >> (16 * i)) & 0xffff for i in range(4)]
    arr = (C.c_uint16 * 5)(*[s for s in sc if s], *([0] * (5 - len([s for s in sc if s]))))
    _keep.append(arr)
    d.alias, d.setcodes, d.type, d.attack, d.attribute, d.race = alias, arr, typ, atk, attr, race
    d.level = level & 0xff
    d.lscale, d.rscale = (level >> 24) & 0xff, (level >> 16) & 0xff
    if typ & 0x4000000:  # TYPE_LINK: DEF column holds the link markers
        d.defense, d.link_marker = 0, df
    else:
        d.defense, d.link_marker = df, 0


@READER_DONE
def card_done(_, __):
    pass


def find_script(name):
    for sub in ("", "official", "goat", "pre-errata", "pre-release", "unofficial"):
        p = os.path.join(EDOPRO, "scripts", sub, name)
        if os.path.exists(p):
            return p


@SCRIPT
def script_reader(_, duel, name):
    p = find_script(name.decode())
    if not p:
        return 0
    buf = open(p, "rb").read()
    return lib.OCG_LoadScript(duel, buf, len(buf), name)


errors = []


@LOG
def log_handler(_, s, typ):
    if typ == 0:
        errors.append(s.decode(errors="replace"))


class R:
    def __init__(self, b):
        self.b, self.i = b, 0

    def u(self, fmt):
        v = struct.unpack_from("<" + fmt, self.b, self.i)
        self.i += struct.calcsize("<" + fmt)
        return v if len(v) > 1 else v[0]

    def loc(self):
        return self.u("BBII")  # controller, location, sequence, position


def respond(t, body, rng, attempt):
    """A legal-ish random answer for select message t; MSG_RETRY makes the caller try again."""
    r = R(body)
    i32 = lambda v: struct.pack("<i", v)
    if t == MSG["SELECT_IDLECMD"]:
        r.u("B")
        opts = []
        for typ, size in ((0, 10), (1, 10), (2, 7), (3, 10), (4, 10), (5, 19)):
            n = r.u("I")
            r.i += n * size
            opts += [(typ, k) for k in range(n) if typ != 2 or rng.random() < 0.1]
        bp, ep = r.u("BB")
        if attempt > 3 or (opts and rng.random() < 0.15) or not opts:
            return i32(6 if bp and rng.random() < 0.8 else 7)
        typ, k = rng.choice(opts)
        return i32((k << 16) | typ)
    if t == MSG["SELECT_BATTLECMD"]:
        r.u("B")
        n = r.u("I"); r.i += n * 19
        m = r.u("I")
        if m and attempt < 3 and rng.random() < 0.85:
            return i32((rng.randrange(m) << 16) | 1)
        m2, ep = r.u("BB")
        return i32(2 if m2 else 3)
    if t == MSG["SELECT_CHAIN"]:
        r.u("B"); r.u("B"); forced = r.u("B"); r.u("II"); n = r.u("I")
        if n and (forced or (attempt < 2 and rng.random() < 0.5)):
            return i32(rng.randrange(n))
        return i32(-1)
    if t in (MSG["SELECT_CARD"], MSG["SELECT_TRIBUTE"], MSG["SELECT_SUM"]):
        r.u("B")
        if t == MSG["SELECT_SUM"]:
            r.u("B"); r.u("I"); lo, hi = r.u("II"); must = r.u("I"); r.i += must * 14; n = r.u("I")
        else:
            r.u("B"); lo, hi, n = r.u("III")
        k = max(1, lo) if attempt < 5 else rng.randint(max(1, lo), max(1, min(hi, n)))
        idx = rng.sample(range(n), min(k, n))
        return struct.pack("<iI" + "I" * len(idx), 0, len(idx), *idx)
    if t == MSG["SELECT_UNSELECT_CARD"]:
        r.u("B"); fin = r.u("B"); r.u("B"); r.u("II"); n = r.u("I")
        if fin or n == 0:
            return i32(-1)
        return struct.pack("<ii", 1, rng.randrange(n))
    if t in (MSG["SELECT_PLACE"], MSG["SELECT_DISFIELD"]):
        p, count, flag = r.u("BBI")
        out, free = b"", [b for b in range(32) if not flag >> b & 1]
        rng.shuffle(free)
        for b in sorted(free[:count], key=lambda b: (b >= 16) == (t == MSG["SELECT_PLACE"])):
            pl = p if b < 16 else 1 - p
            out += struct.pack("<BBB", pl, 0x04 if b % 16 < 8 else 0x08, b % 8)
        return out
    if t == MSG["SELECT_POSITION"]:
        r.u("B"); r.u("I"); pos = r.u("B")
        return i32(rng.choice([b for b in (1, 2, 4, 8) if pos & b]))
    if t in (MSG["SELECT_YESNO"], MSG["SELECT_EFFECTYN"]):
        return i32(rng.randint(0, 1))
    if t == MSG["SELECT_OPTION"]:
        r.u("B"); n = r.u("B")
        return i32(rng.randrange(n))
    if t in (MSG["SORT_CARD"], MSG["SORT_CHAIN"]):
        return struct.pack("<b", -1)
    if t == MSG["ROCK_PAPER_SCISSORS"]:
        return i32(rng.randint(1, 3))
    if t in (MSG["ANNOUNCE_RACE"], MSG["ANNOUNCE_ATTRIB"]):
        r.u("B"); n = r.u("B")
        avail = r.u("Q") if t == MSG["ANNOUNCE_RACE"] else r.u("I")
        bits = [b for b in range(64) if avail >> b & 1][:n]
        v = sum(1 << b for b in bits)
        return struct.pack("<Q", v) if t == MSG["ANNOUNCE_RACE"] else struct.pack("<I", v)
    if t == MSG["ANNOUNCE_NUMBER"]:
        return i32(0)
    if t == MSG["ANNOUNCE_CARD"]:
        return i32(rng.choice(DECK_A + DECK_B + DECK_COVERAGE))
    if t == MSG["SELECT_COUNTER"]:
        r.u("B"); r.u("H"); cnt = r.u("H"); n = r.u("I")
        out = [0] * n
        for _ in range(cnt):
            out[rng.randrange(n)] += 1
        return struct.pack("<" + "h" * n, *out)
    raise ValueError(f"no responder for {NAME.get(t, t)}")


def parse_event(t, body):
    r = R(body)
    if t == MSG["MOVE"]:
        code = r.u("I"); frm = r.loc(); to = r.loc(); reason = r.u("I")
        return dict(code=code, frm=frm, to=to, reason=reason)
    if t in (MSG["SUMMONING"], MSG["SPSUMMONING"], MSG["FLIPSUMMONING"], MSG["SET"]):
        code = r.u("I")
        return dict(code=code, at=r.loc())
    if t == MSG["POS_CHANGE"]:
        code, con, loc, seq, prev, cur = r.u("IBBBBB")
        return dict(code=code, at=(con, loc, seq), prev=prev, cur=cur)
    if t == MSG["CHAINING"]:
        code = r.u("I"); at = r.loc(); r.u("BBI"); r.u("Q"); link = r.u("I")
        return dict(code=code, at=at, link=link)
    if t == MSG["NEW_TURN"]:
        return dict(player=r.u("B"))
    if t == MSG["NEW_PHASE"]:
        return dict(phase=r.u("H"))
    if t == MSG["WIN"]:
        return dict(player=r.u("B"), reason=r.u("B"))
    return None


def fmt_loc(l):
    con, loc, seq, pos = l
    return f"P{con}.{LOC.get(loc, hex(loc))}[{seq}]" + (" fd" if pos & 0xA else "")


def fmt(e):
    t, d = e["t"], e["d"]
    n = names.get(d.get("code"), d.get("code"))
    if t == "MOVE":
        rs = "|".join(v for k, v in REASON.items() if d["reason"] & k)
        return f"MOVE {n}: {fmt_loc(d['frm'])} -> {fmt_loc(d['to'])} ({rs})"
    if "at" in d and isinstance(d["at"], tuple) and len(d["at"]) == 4:
        return f"{t} {n} @ {fmt_loc(d['at'])}" + (f" link {d['link']}" if "link" in d else "")
    return f"{t} {n if 'code' in d else ''} {d}"


def is_extra(code):
    return bool(rows[code][3] & EXTRA_TYPES)


def create_duel(seed, decks=(DECK_A, DECK_B)):
    opts = Options()
    opts.seed[:] = [seed, seed * 7 + 1, seed * 13 + 3, seed * 31 + 5]
    opts.flags = DUEL_MODE_MR5 | 0x10  # PSEUDO_SHUFFLE keeps it deterministic per seed
    opts.team1 = opts.team2 = Player(8000, 5, 1)
    opts.cardReader, opts.scriptReader, opts.logHandler, opts.cardReaderDone = card_reader, script_reader, log_handler, card_done
    duel = C.c_void_p()
    assert lib.OCG_CreateDuel(C.byref(duel), C.byref(opts)) == 0, "OCG_CreateDuel failed"
    for s in ("constant.lua", "utility.lua"):
        assert script_reader(None, duel, s.encode()), f"could not load {s}"
    for team, deck in enumerate(decks):
        for code in deck:
            loc = 0x40 if is_extra(code) else 0x01
            lib.OCG_DuelNewCard(duel, C.byref(NewCard(team, 0, code, team, loc, 0, 0x8)))
    return duel


def process(duel):
    """Run the engine until it needs input; return (status, [(msg_type, body), ...])."""
    status = lib.OCG_DuelProcess(duel)
    n = C.c_uint32()
    p = lib.OCG_DuelGetMessage(duel, C.byref(n))
    buf, off, out = bytes(p[:n.value]), 0, []
    while off < len(buf):
        ln = struct.unpack_from("<I", buf, off)[0]
        out.append((buf[off + 4], buf[off + 5:off + 4 + ln]))
        off += 4 + ln
    return status, out
