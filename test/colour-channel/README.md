# Colour as a third channel alongside pose and title

**Premise tested:** DINOv2 is colour-invariant by construction, so colour carries
information the embedding discards — and it survives blur far better. Adding it as
a weighted term should help, especially once brightness is quotiented out so a
given hue occupies a bounded range.

```bash
python3 test/colour-channel/test_colour_fusion.py --robustness-only   # fast
python3 test/colour-channel/test_colour_fusion.py                     # full
```

## The premise holds

| measurement | value |
|---|---|
| DINOv2 similarity after **180° hue rotation** | **0.9695** |
| DINOv2 self-similarity across the blur gap | 0.8416 |
| Colour descriptor across the blur gap | **0.9970** |

A full hue rotation moves the embedding less than two unrelated cards differ
(p99 = 0.44 centred). Colour is the most blur-robust signal measured.

## Result: it helps, and specifically on the degraded regime

Top-1 against the full 14,481-card database. `alpha` = weight on DINOv2, so
alpha 1.0 is the pose-only baseline.

**eval_video** (19 crops, baseline **10.5%**)

| descriptor | 1.00 | 0.95 | 0.90 | **0.85** | 0.80 | 0.70 | 0.00 |
|---|---|---|---|---|---|---|---|
| **ab (no L)** | 10.5% | 15.8% | 31.6% | **42.1%** | 36.8% | 36.8% | 5.3% |
| rg-chroma | 10.5% | 15.8% | 21.1% | 21.1% | 21.1% | 21.1% | 10.5% |
| grey-world | 10.5% | 15.8% | 15.8% | 21.1% | 15.8% | 15.8% | 26.3% |
| lab (raw) | 10.5% | 15.8% | 15.8% | 15.8% | 15.8% | 10.5% | 0.0% |
| hue-hist | 10.5% | 5.3% | 5.3% | 5.3% | 0.0% | 0.0% | 0.0% |

**eval_real** (33 crops, baseline **60.6%**)

| descriptor | best | at alpha |
|---|---|---|
| frame-white | 63.6% | 0.95–0.50 |
| lab (raw) | 63.6% | 0.95–0.85 |
| ab (no L) | 60.6% | — |
| hue-hist | 57.6% | worse than baseline |

Dropping the L channel — exactly "stop caring how bright it is, keep where the
colour sits" — is the best variant on the hard set: **10.5% → 42.1%**, i.e. 2 → 8
of 19 crops, at 15% colour weight.

## Two results that argue for LEARNING the invariance rather than designing it

**The robustness proxy did not predict real performance.** Self-similarity under
synthetic brightness and colour-temperature shifts, versus the drop under a real
hue change (which *should* drop — it is a different colour, not a different light):

| descriptor | illuminant robustness | hue +30° | useful gap | real eval_video |
|---|---|---|---|---|
| hue-hist | 0.914 | **0.407** | **0.507** | **worst (5.3%)** |
| frame-white | 0.991 | 0.942 | 0.049 | 21.1% |
| grey-world | 0.999 | 0.992 | 0.007 | 21.1% |
| **ab (no L)** | 0.804 | 0.889 | negative | **best (42.1%)** |

`hue-hist` won the invariance-versus-discrimination trade-off decisively and
performed *worst* on real footage. `ab (no L)` scored badly on the proxy — its
warm-shift similarity is 0.2805, since a colour-temperature shift moves along
exactly the a/b axes — and performed best. Hand-designed colour invariance is not
reliably transferring.

**The two eval sets disagree on the winner** — `frame-white` for `eval_real`,
`ab (no L)` for `eval_video`. That is what overfitting to small sets looks like.

## Caveats

- **eval_video is 19 crops.** 42.1% is 8 crops against a baseline of 2. The 95%
  interval on 8/19 is roughly [23%, 64%]; the direction is credible, the magnitude
  is not pinned down.
- **eval_real's gain is one crop** (60.6% → 63.6%). Noise.
- Colour alone collapses (0–26%), so this is strictly a minority-weight term, not
  a replacement.
- Synthetic blur cannot be used to evaluate this: a blurred copy of the index
  image retrieves itself at **100%** from colour alone, because colour is 0.997
  blur-invariant. That is self-retrieval, and it is how this looked like a
  breakthrough before being tested on photographs.
