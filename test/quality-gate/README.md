# Track 1 — quality gate

**Question.** On degraded footage the pipeline emits confident wrong labels
(1.9% precision ungated on `test-vid/0.mp4`). Can we detect, at inference time
and without knowing the answer, that a crop is not identifiable — and abstain
("hold steady / move closer") instead of guessing?

**Answer: yes, but not with the signal we expected.** The working signal is the
retrieval **margin** (top-1 similarity minus top-2 similarity), used *together
with* the existing similarity threshold. Sharpness alone is not sufficient.

Run from this directory:

```bash
python3 test1_signal_separability.py
python3 test2_controlled_degradation.py
python3 test3_end_to_end_video.py --stride 3
```

Raw per-sample outputs land in `results/`.

---

## Test 1 — is there a usable signal? (`test1_signal_separability.py`)

ROC AUC of each candidate gate signal for predicting "is the top-1 prediction
correct", over the 52 labelled eval crops (67.3% accurate ungated).

| signal | AUC | mean (correct) | mean (wrong) |
|---|---|---|---|
| **margin** (top1−top2) | **0.995** | 0.082 | 0.007 |
| margin_rel | 0.983 | 0.088 | 0.011 |
| sim (top-1) | 0.966 | 0.906 | 0.677 |
| contrast | 0.918 | 61.7 | 47.1 |
| area | 0.896 | 805,893 | 252,101 |
| lap (Laplacian var) | 0.874 | 1561 | 238 |
| ten (Tenengrad) | 0.874 | 18,914 | 6115 |
| lap_norm (size-normalised) | 0.696 | 350 | 131 |
| brightness | 0.242 | 118 | 135 |

Within the 41 crops that already pass `sim >= 0.70`, margin scores **AUC 1.000**
while `lap` drops to 0.824 — so margin adds information the shipped similarity
gate does not already have.

Note `lap` collapsing from 0.874 to 0.696 once normalised for crop size: raw
Laplacian variance is substantially measuring *resolution*, not sharpness.

**Caveat.** This comparison is confounded — `eval_real` crops are both sharp and
correct (97.0% acc, median lap 1322) while `eval_video` crops are both blurry and
wrong (15.8% acc, median lap 83). Any signal tracking capture quality looks
predictive. Test 2 removes the confound.

## Test 2 — controlled degradation (`test2_controlled_degradation.py`)

Takes the 35 crops that are correct undegraded and degrades **one variable at a
time**, tracking the same card from correct to wrong. 1120 samples.

Accuracy and mean signal per level:

| blur σ | acc | sim | margin | lap |
|---|---|---|---|---|
| 0 | 100.0% | 0.906 | 0.0819 | 1561 |
| 3 | 100.0% | 0.896 | 0.0731 | 4 |
| 6 | 82.9% | 0.862 | 0.0510 | 2 |
| 11 | 45.7% | 0.801 | 0.0265 | 2 |

| jpeg q | acc | sim | margin | lap |
|---|---|---|---|---|
| 100 | 100.0% | 0.906 | 0.0819 | 1561 |
| 15 | 100.0% | 0.896 | 0.0784 | 1003 |
| 7 | 91.4% | 0.877 | 0.0656 | 950 |
| 5 | 82.9% | 0.854 | 0.0488 | 968 |

AUC with the confound removed:

| signal | AUC |
|---|---|
| **margin** | **0.970** |
| sim | 0.915 |
| ten | 0.814 |
| lap | 0.783 |

**The decisive finding.** `margin` falls monotonically under *every* degradation
(blur 0.082→0.027, downscale →0.033, jpeg →0.049, glare →0.034). `lap` only
tracks blur and downscale — it is essentially **flat** for jpeg (1561→968) and
glare (1561→1172), both of which do break recognition. A sharpness-based gate is
blind to two of the four failure modes; a margin-based gate catches all four.

Operating curve on margin (pooled):

| margin ≥ | coverage | precision |
|---|---|---|
| 0.0145 | 90.0% | 98.6% |
| 0.0207 | 85.0% | 99.3% |
| 0.0272 | 80.0% | 99.8% |
| 0.0337 | 75.2% | 100.0% |

**Caveat.** This pool is built from crops that start out correct, so its base
rate (93.2%) is optimistic; use the shape of the curve, not the absolute
precision, and calibrate against test 3.

## Test 3 — end-to-end on the video (`test3_end_to_end_video.py`)

Every card-front detection in `test-vid/0.mp4` (297 frames sampled, 619
detections, `yolo_conf=0.50`).

| gate | shown | correct | wrong | precision | abstain |
|---|---|---|---|---|---|
| no gate | 619 | 12 | 607 | 1.9% | 0.0% |
| `sim >= 0.70` (current) | 142 | 11 | 131 | 7.7% | 77.1% |
| `sim >= 0.75` | 64 | 2 | 62 | 3.1% | 89.7% |
| `lap >= 100` | 22 | 3 | 19 | 13.6% | 96.4% |
| `margin >= 0.027` | 120 | 11 | 109 | 9.2% | 80.6% |
| `sim>=0.70 AND margin>=0.021` | 27 | 10 | 17 | 37.0% | 95.6% |
| **`sim>=0.70 AND margin>=0.027`** | **19** | **10** | **9** | **52.6%** | **96.9%** |

**The conjunction is what works.** Alone, margin gives 9.2% and sim 7.7%;
together they give **52.6%** — a 6.8× improvement over the shipped gate — while
retaining 10 of the 11 correct labels the current gate finds. It removes 122 of
131 wrong labels (93%) at a cost of one correct label.

The two signals reject different failures, which is why neither suffices alone:

- `sim` low ⇒ "nothing in the index looks like this"
- `margin` low ⇒ "many cards look *equally* like this" (the collapsed-neighbourhood
  case: 36 distinct cards within 0.02 of the truth on these crops)

**Caveat.** Correctness here is an upper bound: the clip contains exactly four
cards, so any label naming one of them counts as correct even if it is on the
wrong box. True precision is no better than shown.

---

## Recommendation

Ship `sim >= 0.70 AND margin >= 0.027` as the display gate, and show a
"hold steady / move closer" hint when a card is detected but gated out.

Honest framing: 52.6% precision is not good enough to present as a confident
answer, and on this clip the system abstains 96.9% of the time. That is the
correct behaviour for footage this degraded (median frame Laplacian variance 13)
— it converts a stream of confident wrong labels into ~10 correct labels plus
silence. It does not make the blurry case work; it stops it lying. Making it
work needs Track 3 (narrower candidate set) or better capture.
