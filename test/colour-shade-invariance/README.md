# Shade-invariant colour encoding

Builds the principled version of "understand a colour brightened and darkened"
and measures whether the principle survives contact with real photographs.

```bash
python3 test_shade_invariance.py
python3 test_shade_invariance.py --rebuild    # after changing a descriptor
```

`results/shade_db.npz` caches the 14,481-card database side (five descriptors plus
raw log-space grids); the first run takes ~5 minutes.

---

## The model

Brightening, darkening and white balance are, to a good approximation, a
per-channel gain (von Kries): `C' = a_c * C`. In log space that is an additive
per-channel offset, so two subtractions make an encoder blind to it:

1. subtract the per-**pixel** mean across channels → removes intensity, so a
   colour and a darker copy of it land in the same place
2. subtract the per-**channel** mean across the region → removes the illuminant
   offset `a_c`, so a warm-lit card matches a cool-lit one

That is `logchrom`, invariant by construction rather than by tuning.

## The invariance works, exactly as designed

Same card, re-lit; 1.0000 = perfectly blind to the change.

| descriptor | darkened ×0.5 | brightened ×1.6 | warm WB | cool WB | gamma 0.6 | **worst** |
|---|---|---|---|---|---|---|
| chroma | 0.9993 | 0.9773 | **0.6747** | 0.9185 | 0.9899 | **0.6747** |
| rank | 0.9986 | 0.9638 | 0.9159 | 0.9212 | 0.9888 | 0.9159 |
| **logchrom** | 0.9999 | 0.9929 | **0.9959** | 0.9981 | 0.9990 | **0.9929** |
| huesat | 1.0000 | 0.9925 | 0.9863 | 0.9654 | 0.9984 | 0.9654 |
| huehist | 0.9999 | 0.9927 | **0.6084** | 0.6098 | 0.9967 | 0.6084 |

`chroma` — the descriptor `test/colour-fusion/` recommended — **collapses to
0.6747 under a warm white balance**, because colour temperature moves along
exactly the a/b axes it keeps. `logchrom` holds at 0.9929 across every case. On
the stated objective this is a decisive win.

## But it loses on real photographs

Top-1 over 14,481 cards, fused as `alpha * dino + (1-alpha) * colour`.

| descriptor | worst-case invariance | best fused (52 crops) | **held-out (5-fold CV)** |
|---|---|---|---|
| DINO only | — | 42.3% | — |
| **chroma** | **0.6747** | **53.8%** | **+7.7pp** |
| rank | 0.9159 | 51.9% | +5.8pp |
| **logchrom** | **0.9929** | 46.2% | **+3.8pp** |
| huesat | 0.9654 | 46.2% | +3.8pp |
| huehist | 0.6084 | 46.2% | +3.8pp |

The ordering is **inverted**: the two least invariant descriptors are the two best
on real footage, and the most invariant one is worth half as much. Ranked by
invariance the list would be logchrom, huesat, rank, chroma, huehist; ranked by
held-out accuracy it is chroma, rank, then a three-way tie.

Two independent measurements agree on this. A parallel run (commit `aeb0bf9`,
`test/colour-channel/`) built a different synthetic proxy — illuminant robustness
against the drop under a real +30° hue shift — and found it *also* anti-predicted
real performance: `hue-hist` won that proxy decisively and came **last** on
eval_video (5.3%), while `ab (no L)` (this directory's `chroma`) scored worst on
the proxy and came **first** (42.1%).

## Why the principle backfires

Invariance is bought by discarding information, and `logchrom` spends two of
colour's three degrees of freedom before it starts: intensity, then the illuminant
offset. What remains is more robust and much less discriminative — across 14,481
cards, that trade is a loss.

It is a bad trade *on this data* specifically. The gap between a database scan and
a video crop here is dominated by blur, print variant and glare, not by white
balance: the Arcana Knight Joker in the footage is a foil against a common-print
scan. Paying discrimination to cancel an illuminant shift that the test data
barely contains is spending on the wrong axis. A dataset shot under genuinely
varied lighting would likely reverse this, so the result is about the evaluation
data as much as the encoder.

## The pairwise "input card vs reference card" version

Most of it collapses algebraically. Fitting a per-channel gain between query and
reference gives `d_c = mean(query_c) - mean(ref_c)`, which is identical to
normalising each side independently — the reference contributes nothing. Adding a
per-channel scale makes it a z-score, again per-side. **Any per-channel affine
alignment reduces to a static descriptor**, and the `rank` transform already
covers every monotonic per-channel map, a strict superset of affine.

The only alignment that genuinely needs the reference is one that **mixes**
channels — a full 3×3 matrix, i.e. a non-diagonal white balance or sensor
cross-talk. Reranking the top 50 candidates by 3×3 alignment residual:

| | eval_real | eval_video | overall |
|---|---|---|---|
| baseline (chroma, alpha 0.85) | 60.6% | 42.1% | **53.8%** |
| + 3×3 align, no penalty | 51.5% | 10.5% | 36.5% |
| + 3×3 align, penalty 0.5 | 54.5% | 15.8% | 40.4% |
| + 3×3 align, penalty 2.0 | 45.5% | 10.5% | 32.7% |

Actively harmful — a 17.3pp loss. This is the predicted over-flexibility failure:
9 free parameters fitted to 36 grid points can map fairly different palettes onto
each other, so every candidate's score rises and the ranking degrades toward
noise. Penalising the off-diagonal recovers some of it but never approaches the
baseline.

## What this says to do instead

Hand-designed colour invariance does not transfer here — the two proxies built for
it both anti-predicted real accuracy, and the one provably-invariant encoder
underperformed the naive one. The reliable route is to *learn* the invariance from
data, which is what the ArcFace run did for blur (+54.3pp held-out in
`test/eval-scale/`): train with aggressive illuminant augmentation and let the
embedding decide what to discard.

## Caveats

- 52 crops; one crop is 1.9pp. The chroma-vs-logchrom gap is 2 crops on held-out
  data, so the *ranking* is soft even though the anti-correlation with the
  invariance proxy is consistent across two independent proxy designs.
- The re-lighting check uses one card and synthetic gains, so it measures the
  encoders' stated invariance, not the real distribution of lighting.
- `eval_video` is 19 crops from one recording session, hence one lighting setup —
  precisely why it cannot reward illuminant invariance.
