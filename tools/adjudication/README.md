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

## Verdict cues that keep showing up

Titles are legible more often than the similarity score suggests, including non-English prints
(`ESSENZA ANTI MAGIA` = Anti-Spell Fragrance). Foil glare shifts hue drastically and is not
evidence of a different card. The low-sim tail of an otherwise clean group is usually a card
back, a hand, a fanned stack, or an object — check it before accepting `all`.
