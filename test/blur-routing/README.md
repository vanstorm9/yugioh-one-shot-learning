# Blur routing: switch to a colour-led model when the crop is too blurry

```bash
python3 test_blur_routing.py
python3 test_blur_routing.py --desc rank
```

Needs `test/colour-shade-invariance/results/shade_db.npz`.

---

## The premise holds: blur does predict DINOv2 failure

ROC AUC of each blur measure against "did DINOv2 retrieve the right card":

| measure | AUC | median if right | median if wrong |
|---|---|---|---|
| card @ 500×730 | 0.715 | 700.4 | 62.8 |
| card @ 224 (model input) | 0.695 | 1933.3 | 378.4 |
| **title strip** | **0.731** | 654.0 | 99.1 |

All three are well above chance, and the medians differ by ~7×. So a blur measure
genuinely knows when DINOv2 is in trouble — the routing signal exists. The title
strip is marginally the best predictor, which is convenient because `title_ocr.py`
already computes it.

## But switching cannot work, because colour is never right *instead* of DINOv2

Over 52 crops:

| | count |
|---|---|
| both DINOv2 and colour right | 18 |
| DINOv2 right, colour wrong | 4 |
| **colour right, DINOv2 wrong** | **0** |
| neither | 30 |

Colour's 18 correct answers are a strict **subset** of DINOv2's 22. It never
rescues a card DINOv2 misses. So the ceiling for *any* rule that picks one model
or the other is 18 + 4 + 0 = **22/52 = 42.3%** — exactly what DINOv2 scores alone.
A perfect oracle router gains nothing.

This is the flaw in the hard-switch framing. Colour alone is not a weaker model
that happens to be better on blurry crops; it is a strictly weaker model
everywhere. Handing it the decision on blurry crops can only lose.

## What colour actually contributes: reordering, not deciding

The blend reaches **53.8%** (50.0% held-out) — well past the 42.3% switching
ceiling. That gain cannot come from colour being independently right, because it
never is when DINOv2 is wrong. It comes from colour at minority weight nudging the
true card up from rank 2 or 3 into rank 1: breaking near-ties, not making calls.

## And one fixed weight already serves both regimes

Split at the median of card@224 sharpness (26 sharper, 26 blurrier):

| alpha | sharper half | blurrier half | all |
|---|---|---|---|
| 1.00 (DINO only) | 50.0% | 34.6% | 42.3% |
| 0.95 | 50.0% | 38.5% | 44.2% |
| 0.90 | 50.0% | 50.0% | 50.0% |
| **0.85** | **50.0%** | **57.7%** | **53.8%** |
| 0.80 | 50.0% | 53.8% | 51.9% |
| 0.70 | 46.2% | 53.8% | 50.0% |
| 0.00 (colour only) | 38.5% | 30.8% | 34.6% |

The sharper half is **flat at 50.0%** for every alpha from 1.00 down to 0.80 —
colour is free there, it costs nothing — while the blurrier half peaks exactly at
0.85. One weight is simultaneously optimal in both regimes, so the two regimes do
not want different weights and a switch has nothing to exploit.

α=0.85 *is* the blur-adaptive answer. It works without measuring blur at all,
because 15% colour never hurts a sharp crop.

## Held-out comparison

Parameters chosen on 4 folds, scored on the 5th, so each rule pays for its
freedom:

| rule | in-sample | held-out | vs DINO | params |
|---|---|---|---|---|
| DINO only | 42.3% | 42.3% | +0.0pp | 0 |
| **fixed alpha** | 53.8% | **50.0%** | **+7.7pp** | 1 |
| switch on card @ 500×730 | 53.8% | 48.1% | +5.8pp | 3 |
| switch on card @ 224 | 53.8% | 48.1% | +5.8pp | 3 |
| switch on title strip | 53.8% | 48.1% | +5.8pp | 3 |

Every switch ties the fixed blend **in-sample at 53.8%** and loses to it held-out.
Three free parameters buy no extra fit and cost one crop of generalisation — the
textbook signature of a rule with more freedom than the data supports.

## Where blur *should* be routed on instead

Blur is a good predictor (AUC 0.731) and that predictive power should not be
wasted — just not on choosing between embeddings. Two uses the data supports:

- **Whether to answer at all.** This is what the existing quality gate does, and
  it is why video precision went from 1.9% to 63.3%. Suppressing a blurry crop is
  worth more than reweighting it, because the ceiling on unreadable crops is ~50%
  regardless of model.
- **Whether to spend on OCR.** Already shipped: `MIN_STRIP_SHARPNESS` skips
  Tesseract when the strip is illegible, cutting per-detection cost from ~1.2 s to
  269 ms. Blur decides *cost*, not *identity*.

## Caveats

- 52 crops; one crop is 1.9pp. The 1.9pp switch-versus-fixed gap is a single crop,
  so the ranking is soft — but the *reason* is not: the "colour right, DINOv2
  wrong" cell is empty, and the per-regime table shows a flat sharp half, both of
  which are structural rather than marginal.
- "Colour only: 0" is an exact zero on small data and probably is not exactly zero
  at scale. The claim that survives is weaker and sufficient: colour alone (18/52)
  is not complementary to DINOv2 (22/52) at the argmax, so switching has little to
  no headroom.
- Thresholds swept over the 20th–80th percentiles of each measure. A threshold
  outside that range is untested, but the flat sharp half means no threshold helps.
