# Sheet adjudication

How unlabelled card crops get labelled. This is the standard procedure for any mining round,
including Houston — not a one-off for r7.

`MIN_SIM = 0.55` in `build_verified_labels.py` is the training-label bar and is deliberately
stricter than the shipped 0.40 display gate. Crops between those bars are usually recognised
correctly but never become training data. This rig recovers them by human-reading the groups.

## The loop

Crops are grouped by their top-1 predicted card. Groups are homogeneous, so a handful of samples
settles the identity of the whole group — one read decides hundreds of crops.

```shell
# 1. render sheets: 4 groups per image, 5 crops spread across each group's similarity range,
#    beside the predicted art and the most common top-2 alternative as a hard negative
python3 -I sheets4.py <repo> <manifest.jsonl> <outdir> <start_group> <n_groups>

# 2. read a sheet, then record + route its 4 verdicts in one call
python3 -I decide_batch.py '[{"i":19,"verdict":"confirmed","accept_rule":"all","note":"..."}]'
```

`decide_batch.py` appends to `decisions.jsonl` and then runs `rebuild_all.py`, which wipes and
rebuilds every delivery directory from the log, so the directories are always a pure function of
the decisions.

Set `ADJ_ROOT` to point the scripts at a different dataset root (defaults to
`~/data/yt_tournament`).

## Verdicts

| verdict | goes to | meaning |
|---|---|---|
| `confirmed` | `CONFIRMED_matches/` -> next finetune | art matches the prediction |
| `confirmed_partial` | split by `accept_rule` | matches, but a sub-range is junk |
| `probable` | `unlabelled_cards_review/probable_2nd_look/` | plausible but not provable |
| `unmatched` | `UNMATCHED_art/` | single card, art does *not* match |
| `not_a_card` | `DETECTOR_hard_negatives/` | not a single card — YOLO background example |

`accept_rule` is `all`, `none`, `h>=N`, or `sim>=F`. The `sim>=` / `h>=` forms keep a good group
while dropping its junk tail; everything they drop lands in `unreadable/`.

## Crop ledger

```shell
python3 -I build_ledger.py <decisions.jsonl>   # -> <ADJ_ROOT>/crop_ledger_r7.csv
```

One row per crop keyed `<card-name>/<file-name>`, joining the manifest (sim/h/w/p_card/top-5), the
decision log (verdict/accept_rule/group) and `final_dataset_r7/train_r7.jsonl` (tier + source). It
survives directory merges: the key identifies a crop no matter which delivery directory it ends up
in. Asserts `tier1 + tier2 + r6 == len(train_r7.jsonl)`.

`tier1` = whole-group confirm, `tier2` = the accepted slice of a `confirmed_partial`/`relabel`,
`r6` = carried over from the previous round. `unadjudicated` rows are the crops below the
adjudicated groups — the pile the MIN_SIM re-measurement targets.

## Resolving `UNMATCHED_art` against the whole gallery

A group whose art does not match its prediction still has a true identity somewhere in the 14,697
gallery cards. Three stages, because one judge cannot read 14k tiles:

```shell
python3 -I unmatched_queries.py   # 6 seeded-random crops per unmatched group -> queries_N.png
python3 -I unmatched_shards.py 42 # gallery -> 42 alphabetical shards, 104 tiles/sheet, 4 sheets each
#   one subagent per shard, each carrying all queries -> nominated tile ids
python3 -I unmatched_finalists.py # one sheet per query, crops beside only its nominees
```

Verdicts land in `<ADJ_ROOT>/unmatched_resolved.json`, keyed by the *wrong* predicted name, with
`card`, `confidence` and `evidence`. `rebuild_all.py` and `build_ledger.py` both read it, so a
rebuild files the group under its true card while `predicted_card` keeps the wrong prediction.

- **One judge per gallery shard, not per query.** Per-query fan-out makes each judge read all 14k
  tiles; per-shard sweeps the gallery exactly once no matter how many queries there are.
- **Judges return tile ids (`S07-042`), never names**, resolved via `shardNN.json` — a hand-typed
  name can rename a directory to a card that does not exist.
- **"No candidate" is the expected answer** from 40 of 42 shards. A judge that nominates something
  from every shard is not discriminating.
- The sweep resolved 4 of 14 groups (3 strong, 1 moderate). Frame colour plus pip count did the
  work; palette alone never settled one.

## Rules learned the hard way

- **Never hand-type a card name.** Resolve it from the manifest by group index. Typing a numeric
  suffix from memory (`Kozmo-Sliprider-0-27551148` vs the real `...-0-94454495`) matched zero
  crops, and the old reconciliation passed because it counted the same empty set on both sides.
  `rebuild_all.py` now asserts the name matches the index.
- **Keep sheets under 1568px on both axes.** Claude downscales anything larger and the tiles stop
  being legible, which is what caps it at 4 groups per sheet.
- **Route per sheet, never in one batch at the end.** An earlier incremental sync double-linked
  188 crops into both `confirmed/` and `unreadable/`; the rebuild asserts one bucket per crop.
- **Don't run the full 14k-class fallback scan.** Rank-depth measurement (`rank_depth.py`) showed
  recall saturates at top-77 (89.7%) and reaches only 93.8% by top-1000, so scanning the whole
  gallery buys ~4 points for ~200x the tokens.

## Auditing `CONFIRMED` for mislabels

`verify_sheet.py <groups.txt> <outdir>` renders one sheet per group for a second opinion: the
labelled gallery art, 2 crops as-mined, the same 2 rotated 180, and 3 distractors from the group's
own rank-2..5. Sample stratified by best-crop similarity, screen with subagents, then re-read every
`mismatch`/`mixed`/`unsure` yourself before believing a number.

The last run (59 groups, 3,008 crops) put the crop-weighted mislabel rate at **0.73% provable,
3.3% worst case**, and every provable error sat in the `sim < 0.25` band — 3.1% of `CONFIRMED`
but essentially all of its bad labels. Dropping that band wholesale is the cheapest cleanup
available.

- **Caption the effective label, not the prediction.** The sheet shows `d["card"]`, but a group with
  verdict `relabel` or a `unmatched_resolved.json` entry carries a different label. Four "errors"
  in that run were corrections the data already had; check the effective label before filing one.
- **The `confirmed_partial` sim cutoffs work.** In all three pooled groups found, the contaminating
  card's crops fell below the group's own `accept_rule` and were already excluded.

## Duplicate groups are a real failure mode

One video (`dh4prPjIGqc`) produced three *pairs* of groups holding the same physical card under two
different labels — g0153/g0233, g0103/g0383, g0228/g0524 — all in the sub-0.25 band. The original
pass caught three such merges with `relabel` and missed two. When two low-sim groups from one video
show the same art, compare their crops directly; if they are the same card and neither name can be
read, send both to `unmatched` rather than guessing which label to keep.

## Verdict cues that keep showing up

Titles are legible more often than the similarity score suggests, including non-English prints
(`ESSENZA ANTI MAGIA` = Anti-Spell Fragrance). Foil glare shifts hue drastically and is not
evidence of a different card. The low-sim tail of an otherwise clean group is usually a card
back, a hand, a fanned stack, or an object — check it before accepting `all`.

## Always run the negative control

A screener that returns 100% `match` is indistinguishable from a screener that cannot see, so an
audit without a control measures nothing. `audit_control.py` re-renders already-screened groups
with the *wrong* card in the LABELLED tile, shuffles the ids, and mixes them with honest sheets;
`audit_rollup.py` reports the clean rate only alongside that measured sensitivity.

```shell
python3 audit_pool.py       # reconstruct groups, replay accept_rule, profile the confirmed pool
python3 audit_sample.py     # certainty stratum + stratified random sample -> sheets
python3 audit_control.py    # planted-mislabel sheets for the same screeners
python3 audit_rollup.py     # crop-weighted rate, with the control's recall beside it
```

`audit_pool.py` must report `group reconstruction mismatches: 0 (exact)` and a crop count equal to
the dataset jsonl's row count. If either disagrees, the sample is not drawn from the training data
and nothing downstream is valid.

## What a group-level audit can and cannot prove

Each sheet shows 8 crops spread across a group's accepted similarity range, so a verdict is an
inference about the whole group from 8 samples. That geometry decides what the number means:

| contamination within a group | chance 8 spread samples catch it |
|---|---|
| 50% | 99.6% |
| 30% | 94.2% |
| 20% | 83.2% |
| 10% | 57.0% |
| 5% | 33.7% |

So this design rules out whole-group mislabels and gross pooling, and is weak against a small
localised pocket. Report the extrapolated rate *and* the rule-of-three bound on the group count —
0 errors in N groups bounds the whole-group rate at 3/N, not at zero.
