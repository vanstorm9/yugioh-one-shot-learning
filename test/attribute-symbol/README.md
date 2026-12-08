# The attribute disc as a colour signal

Does the top-right attribute circle (DARK/LIGHT/EARTH/WATER/FIRE/WIND) carry
usable weight, given that colour fusion already helped the blurry regime?

```bash
python3 test_attribute_signal.py             # ceiling, readability sweep, 52 real crops
python3 test_attribute_signal.py --info-only # ceiling only, no image reads
```

`results/cardinfo.json` is a 20 MB API cache — gitignored, refetched on demand.

**Answer: no, and for a reason that generalises — the disc is too small a target.**
The signal is real and reads at 91.7% on clean scans, but it dies on the only set
that needs help. Not because hue is unstable; because a 0.91%-area region cannot
be localised in an unrectified crop.

---

## 1. The ceiling is low even with a perfect read

Attribute is a 7-way label with a skewed prior, so the right measure is not
entropy but the fraction of the database surviving an exact-match filter,
`sum(p²)` — both query and distractors are drawn from the same skew.

| label | H | survives filter | effective bins | usable bits | share of the 13.83 needed |
|---|---|---|---|---|---|
| attribute | 2.51 | 21.1% | 4.75 | 2.25 | 16% |
| frameType | 2.65 | 23.7% | 4.23 | 2.08 | 15% |
| frame × attribute | 4.20 | 9.5% | 10.51 | 3.39 | 25% |

Naming one card of 14,521 costs 13.83 bits. A perfect attribute read buys 2.25 —
a 4.7× prune, not an identification. And 0.94 of those bits are already available
from the frame colour, which is a far larger and higher-contrast region: on top of
frameType, attribute adds **1.31 bits (2.49× extra pruning)**.

DARK alone is 18.3% of the database; a correct read of DARK still leaves ~2,650
candidates.

## 2. It reads well on clean scans

20-float descriptor over the disc (3×3 rg-chromaticity + median Lab chroma),
deliberately shape-blind — the premise is that the glyph is unreadable when
blurred but the base hue survives. Nearest centroid, 400 cards per attribute:

**91.7% held-out 6-way** against an 18.2% majority prior. So the hue signal is
genuinely there and separable, and the confusions are the ones hue predicts:
FIRE→DARK (18), LIGHT→DARK (12), WIND→WATER (6). Nothing is confused with WATER
from the warm side.

## 3. But the disc is not readable in the regime that needs it

Centroids stay fitted on clean scans, which is the deployment situation: the index
is built from clean scans, the query is a photograph.

| condition | 6-way accuracy |
|---|---|
| clean | 91.7% |
| blur sigma 2 | 91.5% |
| blur sigma 4 | 87.9% |
| blur sigma 8 | 71.7% |
| jpeg q40 (4:2:0 chroma) | 91.7% |
| underexposed ×0.6 | 91.7% |
| **warm white balance (1.15R/0.9B)** | **72.6%** |
| video-like: blur 4 + warm wb + q40 | 65.1% |
| video-like + underexposed | 55.4% |

Two things worth noting against the "hue is just a brightened/darkened version of
itself" assumption. It holds where it should: pure exposure change costs
**nothing** (91.7% → 91.7%), because a per-channel monotonic map is exactly what
chromaticity normalisation quotients out — the same reason the rank transform won
in `colour-fusion`. It fails where the map is not a scalar: a **coloured
illuminant rotates hue rather than scaling it**, and a single warm lamp costs 19pp
on its own, more than 4σ of blur. Chroma subsampling costs nothing measurable,
which was the one prediction that didn't hold up — the disc is ~65 px on a 500 px
video crop, so 4:2:0 still has room.

## 4. On real crops: 13/15 sharp, 0/16 video

| set | attribute read correctly | median blur |
|---|---|---|
| eval_real | **13/15 (86.7%)** | ~1,600 |
| eval_video | **0/16 (0.0%)** | ~83 |

The video result is not a hue failure. Drawing the fixed `DISC = (0.045, 0.115,
0.815, 0.945)` box on the crops shows why:

- **Stardust Dragon (WIND → EARTH, 9 of 16 misses).** The card is tilted inside
  its axis-aligned YOLO box, so the disc box lands entirely **off the card**, on
  the wall behind it. Every one of those nine reads is beige wall, and beige is
  nearest the EARTH centroid. Systematically wrong, with full confidence.
- **Arcana Knight Joker (LIGHT → EARTH/WATER).** The box does land near the disc,
  but the card is a foil and the disc is its most reflective element — a
  blown-out grey blob on purple.

This is the real finding, and it is a property of the *size* of the region, not
of colour. The art window is 34% of the card, so a badly rectified crop dilutes
the descriptor; that is why `colour-fusion` still got 42.1% on this same footage.
A 0.91% window either hits or misses, and when it misses it reads the background.

## 5. A hard prefilter is the wrong shape for this

Read accuracy `q` on a filter that keeps 21.1% of candidates deletes the true card
outright with probability `1-q`. Against the video baseline of 42.3% top-1:

| read acc | top-1 lost before any gain |
|---|---|
| 95% | 2.1pp |
| 90% | 4.2pp |
| 70% | 12.6pp |

At the measured 0% it removes the answer every time. Even at eval_real's 86.7% it
spends 5.6pp to buy pruning on a set where DINOv2 is already at 60.6%. If the disc
is ever used it has to be a soft additive term in the existing
`alpha*dino + (1-alpha)*colour` fusion, where a misread costs score rather than
eliminating the truth.

## 6. What this rules out, and what it doesn't

Ruled out: the disc as a standalone signal or prefilter, on the current crops.

Not ruled out, in rough order of expected value:

1. **Rectify the crop first.** Every conclusion here is downstream of
   axis-aligned YOLO boxes. Perspective-rectifying the card would fix the nine
   off-card reads, and would also sharpen the `ART` window that colour fusion
   already depends on — a bigger win than the disc, for the same work.
2. **Frame colour instead of disc colour.** Nearly the same information (2.08 vs
   2.25 bits), from a region two orders of magnitude larger. `desc_framewhite`
   already samples that band for white balance.
3. If the disc is wanted anyway, **detect the circle** (Hough or a template) and
   read its interior, rather than trusting a fixed fraction.

## Caveats

- 15 and 16 crops per set, and eval_real's monsters are all DARK — the 13/15 does
  not test cross-attribute discrimination on real photographs at all.
- Nearest centroid is deliberately the weakest reader. A stronger classifier would
  raise the clean 91.7%, but it cannot help the failure that matters, which is
  that the box is not on the card.
- Single blur level on eval_video, and the degradation sweep is synthetic.
