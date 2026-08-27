# Similar-card viewer and blur analysis

Interactive side-by-side comparison of confusable cards — whole card and art
crop, clean and blurred — plus the measurement that explains why the pipeline
crops the way it does.

```bash
# viewer: n/space next, p prev, s save, q quit
python3 compare_similar_cards.py --card "Arcana-Knight-Joker"
python3 compare_similar_cards.py                     # most confusable groups

# numbers only
python3 compare_similar_cards.py --card Stardust-Dragon --no-show
python3 compare_similar_cards.py --aggregate 60
```

Retrieval is modelled the way it actually happens: a **blurred query against a
clean index**. An earlier version compared `sim(clean, blurred)` for the true card
against `sim(clean, clean)` for the neighbours, which is apples to oranges and
made every margin meaningless.

Both embeddings are reported, because either alone misleads. ArcFace compresses
the space toward 1.0 so its similarities all look uniformly high; the frozen
backbone spreads them out and is far easier to read.

---

## Aggregate: 60 cards, 4 nearest neighbours each

Blur sigma 2.2 with 3.5× downscale. "Wrong card wins" means a neighbour outranked
the true card.

| embedding | view | query | median margin | wrong card wins |
|---|---|---|---|---|
| frozen | whole card | sharp | +0.1697 | **0.0%** |
| frozen | whole card | blurred | +0.0548 | **13.3%** |
| frozen | art crop | sharp | +0.2931 | **0.0%** |
| frozen | art crop | blurred | +0.0446 | **28.3%** |
| lora | whole card | sharp | +0.0125 | 0.0% |
| lora | whole card | blurred | +0.0077 | **1.7%** |
| lora | art crop | sharp | +0.0146 | 0.0% |
| lora | art crop | blurred | +0.0032 | **21.7%** |

Four things fall out of this.

**Sharp images are a solved problem.** Both views retrieve correctly 100% of the
time. Nothing in this project's difficulty comes from card similarity per se.

**The art crop is the MORE discriminative view when sharp** — median margin
+0.2931 against +0.1697 — and the *less* discriminative one when blurred, failing
28.3% of the time against 13.3%. That inversion is the whole story behind dropping
`imgArtCropper`: artwork detail is high-information but fragile, while border
colour, name position and level stars are lower-information but survive
downsampling. Measured separately, removing the crop improved the true card's
mean rank roughly 20×.

**The fine-tune is genuinely more blur-robust.** On the whole card, LoRA fails
1.7% of the time where the frozen backbone fails 13.3% — an 8× reduction. That is
independent confirmation of the +54.3pp held-out result from
`test/eval-scale/`, arrived at by a completely different measurement.

**The fine-tune does not rescue the art crop** (21.7% failures). The crop choice
matters regardless of which embedding is used, so these are separate fixes rather
than substitutes.

Also visible: LoRA's margins are an order of magnitude smaller in absolute terms
(+0.0077 against +0.0548) despite being more *reliable*. That compression is
exactly what broke the shipped gate thresholds and forced the per-index
calibration in `test/calibration/`.

## Worked example: Arcana Knight Joker

Frozen embedding, blurred query against clean index:

| candidate | whole card | art crop |
|---|---|---|
| **TRUE CARD** | **0.7791** | **0.4583** |
| Assault Slash | 0.7323 | 0.4625 |
| Armed Dragon Thunderbolt | 0.7000 | **0.5915** |
| Evil HERO Inferno Wing | 0.6500 | 0.4617 |

On the whole card the truth leads by +0.0468. On the art crop it *loses* to Armed
Dragon Thunderbolt by −0.1332 — three different cards beat it. The neighbours are
Trap cards with unrelated artwork; they win purely because blur has erased the
detail that separated them.

## Caveats

- Neighbours come from the shipped LoRA index, so the groups are the ones that
  embedding finds confusable. A frozen-index selection would surface a partly
  different set.
- One synthetic blur level (sigma 2.2, 3.5× downscale). It sits in the measured
  real range but is not a sweep.
- 60 cards × 4 neighbours. Enough for the ~2× and ~8× effects above; not enough to
  separate, say, 1.7% from 3%.
- The automatic group picker samples 2,500 cards rather than doing the full
  14.5k² pairwise comparison, and its top similarity of 1.0000 is the handful of
  duplicate database images documented in `test/cluster-routing/`.
