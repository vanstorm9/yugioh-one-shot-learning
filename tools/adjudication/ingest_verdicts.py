"""Validate adjudicator verdict blocks and append them to the Houston decision log.

Each input file is a JSON array of {i, verdict, accept_rule, note, ...} as returned by one
adjudication subagent. Card names are resolved from groups_index.json by index -- an agent
never supplies a name, so a transposed block fails loudly here instead of mislabelling.
"""

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path.home() / "data/yt_tournament/houston"

VERDICTS = {
    "confirmed",
    "confirmed_partial",
    "probable",
    "relabel",
    "unmatched",
    "not_a_card",
}
NEGATIVE_KINDS = {
    "player_face",
    "broadcast_overlay",
    "playmat_zone",
    "playmat_art",
    "venue_signage",
    "deck_box",
    "hands_and_mat",
    "dice_and_tokens",
    # coined by Houston adjudicators; descriptive only, routing ignores the kind
    "card_back",
    "player_body",
    "venue_merch",
    "multi_card",
}


def check_rule(rule):
    if rule == "all":
        return
    for prefix, cast in (("sim>=", float), ("h>=", int)):
        if rule.startswith(prefix):
            cast(rule[len(prefix) :])
            return
    raise ValueError(f"unparseable accept_rule {rule!r}")


def validate(rows, lo, hi, groups, src):
    seen = {}
    for r in rows:
        i = r["i"]
        if not isinstance(i, int):
            raise ValueError(f"{src}: non-integer index {i!r}")
        if not lo <= i <= hi:
            raise ValueError(f"{src}: index {i} outside assigned block {lo}-{hi}")
        if i in seen:
            raise ValueError(f"{src}: duplicate index {i}")
        seen[i] = r

        v = r["verdict"]
        if v not in VERDICTS:
            raise ValueError(f"{src}: group {i} unknown verdict {v!r}")
        check_rule(r.get("accept_rule", "all"))

        if v == "not_a_card":
            k = r.get("negative_kind")
            if k not in NEGATIVE_KINDS:
                raise ValueError(f"{src}: group {i} not_a_card with bad negative_kind {k!r}")
        if v == "relabel":
            t = r.get("true_card_i")
            if not isinstance(t, int) or not 0 <= t < len(groups):
                raise ValueError(f"{src}: group {i} relabel with bad true_card_i {t!r}")

    missing = sorted(set(range(lo, hi + 1)) - set(seen))
    if missing:
        raise ValueError(f"{src}: missing {len(missing)} groups, first few {missing[:10]}")
    return [seen[i] for i in range(lo, hi + 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "block",
        nargs="+",
        help="lo:hi:path.json -- assigned index range and the agent's verdict file",
    )
    ap.add_argument("--out", default=str(ROOT / "decisions_houston.jsonl"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    groups = json.loads((ROOT / "groups_index.json").read_text())
    by_i = {g["i"]: g for g in groups}

    out = pathlib.Path(a.out)
    existing = {}
    if out.exists():
        for line in out.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                existing[d["i"]] = d

    merged = dict(existing)
    added = 0
    for spec in a.block:
        lo_s, hi_s, path = spec.split(":", 2)
        lo, hi = int(lo_s), int(hi_s)
        rows = json.loads(pathlib.Path(path).read_text())
        rows = validate(rows, lo, hi, groups, pathlib.Path(path).name)
        for r in rows:
            if r["i"] in existing:
                raise ValueError(f"group {r['i']} already decided; refusing to overwrite")
            g = by_i[r["i"]]
            d = {
                "i": r["i"],
                "verdict": r["verdict"],
                "accept_rule": r.get("accept_rule", "all"),
                "note": r.get("note", ""),
                "card": g["card"],
                "n": g["n"],
            }
            if "negative_kind" in r:
                d["negative_kind"] = r["negative_kind"]
            if "true_card_i" in r:
                d["true_card_i"] = r["true_card_i"]
                d["true_card"] = by_i[r["true_card_i"]]["card"]
            merged[r["i"]] = d
            added += 1
        print(f"{pathlib.Path(path).name}: {hi - lo + 1} groups validated ({lo}-{hi})")

    tally = {}
    for d in merged.values():
        tally[d["verdict"]] = tally.get(d["verdict"], 0) + 1
    print(f"\nadded {added}, log now holds {len(merged)} of {len(groups)} groups")
    for v, c in sorted(tally.items(), key=lambda kv: -kv[1]):
        print(f"  {v:20s} {c}")

    if a.dry_run:
        print("\ndry run, nothing written")
        return

    tmp = out.with_suffix(".jsonl.tmp")
    with tmp.open("w") as f:
        for i in sorted(merged):
            f.write(json.dumps(merged[i]) + "\n")
    tmp.replace(out)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    sys.exit(main())
