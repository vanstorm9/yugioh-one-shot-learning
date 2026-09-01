# Colour features alongside DINOv2

Tests two claims: that DINOv2 discards colour, and that a cheap colour descriptor
can be fused back in to help the blurry regime.

```bash
python3 test_colour_features.py                       # descriptors alone, then fusion sweep
python3 test_colour_features.py --alphas 1.0 0.9 0.8
```

The database side is cached to `results/colour_db.npz` (14,481 cards, six
descriptors); the first run takes a few minutes, later ones are instant.

---

## DINOv2 is close to colour-blind

Rotating a card's hue by 180° drops its self-similarity only to **0.9695** — a
smaller change than the gap between two *unrelated* cards (p99 0.44 mean-centred).
So recolouring a card barely moves it in the embedding, which is exactly the
Malefic Blue-Eyes failure: the same artwork in a different palette, ranked 30th.

Colour is meanwhile almost perfectly blur-invariant — **0.997** across the blur
gap, against DINOv2's 0.842. Blur destroys the detail DINOv2 keys on and leaves
colour layout essentially untouched.

## But naive colour does not transfer to real photographs

| test | naive Lab descriptor |
|---|---|
| synthetic (blurred copy of the indexed image) | **100.0%** top-1 over 14,481 cards |
| eval_real | 51.5% |
| eval_video | **0.0%** |

The synthetic 100% is self-retrieval and means nothing: colour barely changes
under blur, so the descriptor was matching itself. Colour is blur-robust but not
**capture**-robust — white balance, exposure, glare, sleeves and print variants
all move it. The Arcana Knight Joker in the test footage is a foil with silver
name text where the database scan is a common print with black text.

## Illumination normalisation is what makes it work

Descriptor alone, real photographs against the 14,481-card database:

| descriptor | what it removes | eval_real | eval_video |
|---|---|---|---|
| lab6 | nothing (baseline) | 51.5% | 0.0% |
| greyworld | a global illuminant | 51.5% | 0.0% |
| zscore | per-channel mean and scale | 54.5% | 36.8% |
| chroma | luminance entirely (a,b only) | 51.5% | 5.3% |
| **rank** | any monotonic per-channel map | **54.5%** | **42.1%** |
| hist_ab | spatial layout | 30.3% | 0.0% |
| *DINOv2* | — | *60.6%* | *10.5%* |

On the blurry video, rank-transformed colour alone scores **42.1%** against
DINOv2's **10.5%** — 4× better, from a 108-float descriptor with no network. The
rank transform wins because exposure changes and white balance *are* monotonic
per-channel mappings, so ranking values within the region cancels them by
construction while keeping the ordering of colours.

`hist_ab` is the control: discarding spatial layout costs more than any
normalisation gains, so what helps is *where* the colours are, not which.

## Fusion

Concatenating weighted unit-norm blocks and taking cosine is algebraically the
same as a weighted sum of the two cosines,

    cos([au, bv], [au', bv']) = (a²·u·u' + b²·v·v') / (a² + b²)

so `alpha * dino + (1-alpha) * colour` covers the concatenate-before-softmax
architecture exactly; only the weight needs sweeping.

| rule | eval_real | eval_video | overall (52) |
|---|---|---|---|
| DINO only | 60.6% | 10.5% | 42.3% |
| **chroma, alpha 0.85** | **60.6%** | **42.1%** | **53.8%** |
| rank, alpha 0.70 | 57.6% | 42.1% | 51.9% |
| rank, adaptive on sharpness | 60.6% | 42.1% | 53.8% |

Colour helps the blurry set and slightly *hurts* the sharp one, which suggests
weighting colour by blur. It does help `rank` (51.9% → 53.8%), but plain `chroma`
at a fixed 0.85 reaches the same place with no adaptation — so the adaptive rule
buys nothing here and is not worth its extra knob.

## How much of this is real

Six descriptors × 8 alphas × 6 adaptation rules were all scored on the same 52
crops, so the 53.8% is a tuned number. Choosing alpha honestly:

**5-fold cross-validation** — alpha picked on 4 folds, scored on the held-out fold:

| fold | alpha* | held-out DINO | held-out fused |
|---|---|---|---|
| 0 | 0.90 | 4/11 | 5/11 |
| 1 | 0.85 | 7/11 | 6/11 |
| 2 | 0.85 | 4/10 | 4/10 |
| 3 | 0.85 | 5/10 | 6/10 |
| 4 | 0.85 | 2/10 | 5/10 |
| **pooled** | | **22/52 = 42.3%** | **26/52 = 50.0%** |

**+7.7pp (+4 crops)**, about a third smaller than the tuned +11.5pp. One fold
regressed. Alpha lands on 0.85 in 4 of 5 folds, so the weight itself is stable —
it is the size of the win that the sweep overstated.

## Caveats

- **52 crops.** One crop is 1.9pp. A +4-crop effect is suggestive, not settled;
  the direction is corroborated by three independent descriptors (chroma, zscore,
  rank) all beating DINO-only, which is harder to get by luck than one config.
- Nothing here is wired into production. Shipping it would need the confidence
  gate re-calibrated: thresholds like `sim >= 0.9896` are defined on the DINO-only
  score, and fusion changes the scale of every similarity.
- Single blur level on eval_video, not a sweep.
- The art window is the fixed `ART = (0.19, 0.68, 0.09, 0.91)` fraction, so a
  badly rectified crop pollutes the descriptor more than it does DINOv2.
