# Sheet adjudication rubric

You are judging 4-up adjudication sheets of mined Yu-Gi-Oh card crops against official card art.

## Sheet layout

Each sheet PNG has **4 group rows**. Each row is:

`[<group index>] <Predicted-Card-Name>   n=<group size>`

then left to right:
- **5 crop tiles** sampled evenly across the group's similarity range: **tile 1 = highest sim, tile 5 = lowest**.
  Under each tile: `<sim> h<pixel height of the crop>`.
- **PREDICTED** (200 px wide): the official gallery art of the predicted card. This is the hypothesis.
- One more thumbnail (110 px, right edge): the group's most common **top-2 alternative** — a hard negative.
  It is often the archetype sibling, and it is the thing most likely to fool you.

The 5 tiles are a *sample* of n crops, so a threshold you set applies to the whole group, not just the tiles.

## What you are deciding

For each of the 4 groups, output one verdict object. Judge **identity** (is the object in the tiles the
predicted card?) and **where the group stops being that card** (the tail is usually junk).

## Verdict vocabulary

| verdict | meaning | routes to |
|---|---|---|
| `confirmed` | every tile is the predicted card | CONFIRMED_matches (all n) |
| `confirmed_partial` + `accept_rule: "sim>=X"` | card above the threshold, junk below | split: above → confirmed, below → unreadable |
| `probable` | plausibly the card but not verifiable | probable_2nd_look (held, recoverable) |
| `unmatched` | definitely a card, definitely NOT this card, true card unknown | UNMATCHED_art |
| `not_a_card` + `negative_kind` | the crops are not single cards | DETECTOR_hard_negatives |
| `relabel` + `true_card_i: <group index>` | it is actually the card of another group on a sheet you saw | confirmed under that name |

**There is no `unreadable` verdict.** For a group where *nothing* is identifiable, use
`confirmed_partial` with `accept_rule: "sim>=1.0"` — an unreachable threshold sends the whole group
to `unreadable/`.

`negative_kind` values already in use: `player_face`, `broadcast_overlay`, `playmat_zone`,
`playmat_art`, `venue_signage`, `deck_box`, `hands_and_mat`, `dice_and_tokens`.

## Decision policy

**Confirm when** you can point to a concrete, matching feature:
- the **title is legible** (even partially, even upside-down, even in another language) → strongest evidence, confirm
- a readable **ATK/DEF stat line** matching the predicted card
- **level/rank pip count** matching, plus frame colour matching
- a distinctive art silhouette that the hard negative does not share

**Do NOT confirm on palette alone** when the hard negative shares that palette.

**These DO count as separating features, even against an archetype sibling** — don't hold a group when
one of them is present:
- **Frame type mismatch**: the negative is a Spell/Trap but the tiles show a Link frame (arrow markers
  at the edges), or an Xyz (rank pips), or a Fusion (purple), or vice versa.
- **Pip/rank count** you can actually count, differing from the negative's.
- A **stat line** you can read.
Frame type is usually resolvable even through heavy glare, so check it before defaulting to `probable`.

**Hold as `probable` when:**
- the hard negative is the **archetype sibling** and no feature separates them
  (Kewl Tune, Melffy, LiveTwin, Sunavalon, Tearlaments, Mikanko, Ryzeal, Angelechy are known traps)
- every tile is **h < 100 px** — too small to resolve (the small-crop class)
- the art is plausible but glare/darkness hides every distinguishing detail *and* a rival candidate exists

**Expect these, they are normal and do NOT mean a wrong prediction:**
- **180° rotation** is pervasive (opponent's side of the table). Signs: the rules text box sits at the
  **top**, the title band at the **bottom**, level pips at the **bottom-left**. A correct, large, clean
  card that is inverted scores ~0.17-0.30 where its upright twin scores ~0.50. Confirm it anyway; note it.
- **Holo colour shift** — the same card appearing green, pink, cyan, purple across tiles.
- **Glare streaks** from sleeves and lighting.

**Tail junk to cut with a threshold** (set the threshold just *above* the junk tile's sim):
player faces/heads, hands, fanned stacks of several cards, card backs, playmat shots, broadcast overlays.

**Whole-group `not_a_card`** when none of the 5 tiles is a single card: art bleeding edge-to-edge with
no frame/title bar/text box is a **playmat**, not a card — even when the mat is printed with that
card's own artwork.

## Known cross-group identities (do not re-litigate)

- The white/gold armored gauntlet on red rays (edge-to-edge, h119-129) = groups 237 and 279 = `playmat_art`.
- A pale pink glare-blown card appears as groups 46, 231 and 325 — if you see it again, `probable` and say so.

## Output format

Return **only** a JSON array, one object per group, in sheet order. No prose, no markdown fence.

```json
[{"i": 331, "verdict": "confirmed_partial", "accept_rule": "sim>=0.25",
  "note": "What you saw per tile, the feature that decided it, and what the threshold cuts."},
 {"i": 332, "verdict": "probable", "accept_rule": "all", "note": "..."}]
```

- `i` MUST be the group index printed on the sheet row. Never a card name — names are resolved from the
  manifest by index downstream. Getting `i` wrong mislabels a different card entirely.
- `accept_rule` is `"all"` for every verdict except `confirmed_partial`.
- `note` is the evidence trail; be specific about tiles and sims. It is read later by a human.
- Include `negative_kind` only with `not_a_card`; include `true_card_i` only with `relabel`.

## Hard rules

- **Do not run any script.** Do not touch `decide_batch.py`, `rebuild_all.py`, or `decisions.jsonl` —
  routing is serialized by the orchestrator and a concurrent write corrupts the whole tree.
- Read only the sheet PNGs you were assigned.
- If a sheet file does not exist, say so for that sheet and continue.
- When genuinely unsure, choose `probable`. A held group is recoverable; a wrong `confirmed` poisons
  training labels and is not.
