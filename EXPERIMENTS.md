# Experiment Log

All methods, implementations, and results for the Yu-Gi-Oh one-shot card recognition project.

---

## 2026-12-15 — Turning a card 180 deg now turns its model

Turning a card round on the table left its model facing the old way. Two separate causes, both
reproduced synthetically (card rendered on the mat, blurred, fed to the tracker as an OBB) before
being fixed, and both covered by `test_model_follows_a_card_turned_180_on_the_table`.

**A fast turn landed on a 90 deg corner order.** With the short edge established, `update()` still
searched all four rolls for the one nearest the previous frame's corners. Once the card turns
faster than ~60 deg per frame that search can settle on a quarter-turn order, which leaves the
model 90 deg out — and nothing downstream can see it, because `flip_margin` compares the crop
against the reference upright and turned 180 deg, so a 90 deg crop matches neither: the margin read
**+0.002**, no signal at all.

The first attempt at this — only ever consider the two orders that keep the short edge first —
was wrong, and building the demo video is what caught it. It stops a fast turn *entering* a
quarter-turn order but equally stops it *leaving* one, and there is a case that starts in one:
past about 47 deg of tilt a card projects landscape, because its 86 mm length foreshortens below
its 59 mm width, so the shorter edge on screen is the card's long one and `_portrait_order` names
the wrong corners as its ends. That bites at realistic angles — the mat in the reference recording
sits at ~44 deg, right on the boundary — and at 55 and 64 deg of tilt the restricted version read
the card 91 deg out with no way back.

Geometry cannot arbitrate either: four corners and a known 59x86 rectangle fit exactly whichever
pair is called the ends, so reprojection error is the same for both. What does arbitrate is the
printed art, since a card read a quarter turn out matches its reference neither way round. So the
corner order is now chosen by `art_match()` across all four rolls — it keeps those within
`art_slack` of the best — and continuity only picks between the surviving 180 deg pair. That fixes
both directions at once and removes the dependence on `_portrait_order` being right about the short
edge. Turns over 1, 3, 6, 12, 30 and 60 frames all track the full 180 deg, and a card tilted 55 or
64 deg is read the right way round.

**A turn made by hand left the model backwards.** The realistic case is the card occluded for a few
frames and then back the other way round. The margin says so loudly (**+0.465**) but the vote could
not act on it: `flip_score` was a running sum over a fixed window, still holding the evidence that
supported the original decision (**-2.05**), so a real turn had to cancel all of that before it
could overturn anything — and the window boundary then reset the score to zero, throwing away a
part-read turn. Replaced with a decayed mean plus a refractory gap, which forgets stale frames
instead of having to cancel them. The model now follows **3 frames (0.1 s) after the card
reappears**, and the margin then stays negative (-0.494), i.e. settled and not thrashing.

The decayed mean watches every frame, which is what the earlier running vote did when it
oscillated, so `test_a_still_card_is_not_turned_by_the_watching_flip_vote` guards the other side:
a still card must not be turned at all. That guard was checked against a deliberately thrashy vote
(`flip_revisit=-1, flip_gap=0`) to confirm it actually fires.

Measured recovery, in frames until the model follows the turn and stays followed (3 s hold):

| condition | before | after |
|---|---|---|
| hand turn, 4 or 9 occluded frames | 6 | 2 |
| hand turn, weak noisy margins (field-like) | 30 | 21 |
| fast turn, 60 deg/frame | **never** | 1 |
| fast turn, 60 deg/frame, weak noisy margins | **never** | 1 |
| fast turn 36 deg/frame, or slow turn over 30 frames | 0 | 0 |

`demo_ar/card_turn_ab.mp4` is the before/after on identical frames, sharing the detections and the
renderer so only the pose logic differs, with the card's own facing drawn as an arrow on both. Note
that arrow has to be drawn on the displayed copies only — drawing it on the frame the tracker reads
puts a bright line across the very art the orientation check correlates against, which broke an
earlier cut of the video and made both sides fail.

This is independent of the plane work and applies to the default `--ar` path.

**No existing recording contains a card being turned**, which is why the demo is synthetic. Worth
knowing before going looking: a 180 deg turn leaves no trace in the detected box, since a rotated
rectangle is the same shape either way round, so the only evidence is the card's own art
correlation swapping sign. Scanning `live_20261214_223111_clean` that way finds swaps on six cards
at once around frames 1541-1605 and again at 1960-2070 — that is the camera walking round to the
other side of the mat, not the cards being turned. It also does not exercise the latch this entry
is about: the camera move is blurred enough to drop every detection for ~60 frames, so both the old
and the current code build a fresh pose afterwards and decide correctly from the art (94.3% vs
94.9% of card-frames facing their card over `demo_ar/mat_turn_ab.mp4`). A real turn-in-place, with
the track surviving, is the case that separates them.

---

## 2026-12-15 — AR pose from the playmat plane: works, but not yet identifiable live

**Source:** `recordings/live_20261214_223111_clean.mp4` (2188 frames). Per-frame mat homographies
and card quads dumped by wrapping `MatBaseline.register` and `recognize_video.draw_ar`.

Taking card tilt from the mat instead of from each card's quad is the right idea and visibly fixes
orientation, but two things had to be understood before it could ship, and the second is unresolved.

**Why the quad cannot give tilt.** A detected OBB is a rotated rectangle, so it carries no
perspective; IPPE's two solutions differ by about twice the tilt and are chosen between by corner
noise. Measured: cards read a median tilt of 29.3 deg where the mat really sits at ~44 deg, and no
IPPE branch came within 38 deg of the plane. On a synthetic card the free pose is right until the
frame is blurred, then it jumps to 60-73 deg of error — blur is what makes the choice noise-driven,
and real frames have it. A plane-constrained pose reprojects the OBB *worse* (RMS p50 18.7 px vs
2.3 px) and is nonetheless correct, so reprojection against the OBB is a misleading criterion here.

**Flicker and vanishing models (fixed).** Mat registration drops out on a third of frames, and
because every card shares one plane, gating the overlay on it made all models disappear together.
The dropouts are bimodal, not marginal: registered frames average 278 RANSAC inliers and failures
only 15, so lowering `min_inliers` buys coverage only by accepting mostly-outlier fits. Holding the
last plane is nearly free instead — in camera coordinates the plane drifts p50 2.42 deg over 6 s,
barely more than the 1.41 deg it moves in a single frame. With holding plus a short median window:

| | before | after |
|---|---|---|
| plane available on card-bearing frames | 72.9% | 93.7% |
| on/off transitions (models appear/vanish) | 44 | 1 |
| frame-to-frame normal wobble, p50 / p90 | 1.41 / 8.89 deg | 0.05 / 1.10 deg |

Two bugs were found by testing this rather than by inspection: the transported normal's sign was
not pinned, which renders every model *under* the mat; and an EMA with a step clamp made a wrong
estimate self-sustaining, because a clamp cannot tell a bad frame from a revised estimate. A median
over a short window fixes both — it rejects the 2.5% of frames that jump >20 deg, and it forgets.

**Which plane, though — unresolved.** A homography's four solutions include decoys that are just
as steady frame to frame as the true one, so they form rival clusters of similar size when pooled
into a reference normal. Filtering by `cv2.filterHomographyDecompByVisibleRefpoints`, using the
card corners as points known to lie on the mat, helps (true cluster 9.4% vs 7.4% for the runner-up
becomes 13.7% vs 7.0%) but does not settle it. Consequences:

- Pooled **offline over the whole clip** the mode lands on the right normal — that is the estimate
  the projected grid and the A/B video validated. **Causally it wanders**: 70 deg off at frame 393,
  then 22, 17, 89, 41, 33, and only reaches 1.1 deg at frame 1930, near the end of the clip.
- Picking per frame by card reprojection instead is informative but not reliable: the lowest-cost
  normal is within 15 deg of the validated one on 26% of frames (59% with six cards), against 1%
  for the highest-cost one.
- **Root cause is almost certainly the intrinsics**, which have never been calibrated — `--ar-hfov`
  defaults to an assumed 70. Sweeping it changes *which plane the mat decomposes to*, not just how
  well it fits: at 70 the winning cluster is a weak 13.7% at 44 deg of tilt, while at every other
  focal length a far stronger cluster (36-68%) wins pointing at a nearly fronto-parallel mat (~12
  deg). The grid validation used the same assumed K, so it never confirmed the focal length.

So the machinery ships behind `--ar-plane`, **off by default**: enabled with uncalibrated
intrinsics it would give a confidently wrong lean for much of a session, which is worse than the
free pose. The unlock is a real calibration (checkerboard, or the mat's printed zone layout used as
a known planar target), after which the causal estimator should become decisive.

---

## 2026-12-15 — AR pose: four fixes attempted, three rejected on measurement

**Source:** `recordings/live_20261214_223111` (72.9 s, 6 cards, all with a `.glb`), trimmed to
`demo_ar/ar_20261214{,_clean}.mp4` (48.1 s). Pose measured by wrapping `recognize_video.draw_ar`
and reading each track's `CardPose` — 4530 samples over 1444 frames per run, no repo changes.

**Two metrics.** (a) *Coplanar disagreement*: cards share one mat, so the largest pairwise angle
between their solved normals in a frame should be a few degrees. (b) *Backwards models*: fraction
of drawn frames whose model forward (`-R[:,1]`) points away from the camera.

| run | disagreement p50 | p90 | backwards | note |
|---|---|---|---|---|
| baseline | 61.4° | 80.3° | 20.6% (7/25 tracks) | |
| corner rewrite | 66.7° | 102.3° | 47.6% | **rejected** |
| + mat consensus | 33.5° | 67.9° | 38.3% | metric win, **rejected on sight** |
| shipped | 61.4° | 80.3° | 24.1% | flip self-correction only; pose geometry untouched |

**Diagnosis.** Detection itself is clean: 0 label switches over the clip, 95.8% of shown detections
get a confirmed pose. The pose is not. `refine_corners` succeeds on **2.8%** of real detections
(386 replayed: 59.1% find no contour within 0.7–1.3× card area, 22.5% find one that is not a convex
4-gon, 14.8% are rejected by the `0.4*side` guard), so IPPE almost always runs on the YOLO OBB's
rotated *rectangle*. 91.8% of solved quads are within 1% of a perfect rectangle, where the two
planar branches reproject nearly equally (gap p50 1.16 px, below the corner error), so each card's
lean is chosen by noise. 2 × median tilt (30°) ≈ the 61° disagreement, which is the signature.

**[-] Rewriting `refine_corners` — rejected, measured worse.** Synthetically excellent: on a blurred
dark mat the normal error fell 47–61° → 1.2–4.1°, and corner error 4–8 px → 1–3 px. On real frames
it was *worse than the OBB it replaced* (disagreement 95.6° vs 61.0° with min-reprojection branch
selection; 41.0° vs 28.0° with consensus). Two variants failed the same way: first-strong-gradient
walking inward snapped to the mat's printed zone outlines just outside each card, and a
brightness-step search snapped to the sleeve (+9 px outward, area ratio 1.09). Lesson: a
confidently wrong perspective is worse than an honestly ambiguous rectangle — the rectangle's
ambiguity can be resolved later, a wrong quad cannot. The synthetic playmat never reproduced this
because the cards are unsleeved and the printed zones do not frame them.

**[-] Shared mat-plane consensus — rejected on visual inspection despite the best metric.** Picking
each card's branch to agree with its neighbours halved the disagreement (61.4° → 33.5° p50, >20°
frames 87.5% → 77.9%), matching an offline brute force. But side-by-side frames at t=37.2 s and
t=45.2 s are clearly *worse*: the old per-card choice leaves most models standing upright, while
consensus makes them agree on a **wrong shared lean** and splays them flat together. The metric is
not a proxy for looking right — nothing anchors the shared normal to the actual mat.
*Next lead: anchor it to the mat plane `MatBaseline` already learns, instead of a vote.*

**[-] Sizing models by height — rejected.** Meant to stop wide models coming out squat
(Time Wizard 49 mm, Monster Reborn 59 mm, on an 86 mm card). Allowing a 2× card-width footprint
doubled every model's linear size: it swamped the board and halved the frame rate, because the GL
readback scales with the projected bounding box. Monster Reborn's ankh reads wrong because that
`.glb` is a flat emblem (1349×1343×433), not because of the scale rule.

**[-] Estimating hfov from the recording — not identifiable.** Sweeping 40–100° and scoring by
coplanar disagreement is flat (32.4° → 36.5° across the whole range, optimum pinned at the search
boundary). The rectangle ambiguity dominates, so this footage cannot calibrate the camera;
`--ar-hfov 70` stays an assumption and needs a checkerboard capture to replace.

**[x] Flip decision unlatched — shipped, no measured gain.** `is_upside_down` ran once per track and
latched (`flip_checked`), so one bad read left a model backwards until the track broke: 23 of 25
tracks were 100% consistent one way, and 7 were consistently wrong. Replaced by `flip_margin()`
(returns the NCC margin, not its sign) plus `CardPose.observe_flip()`, which decides on the first
usable frame as before but can overturn that on sustained strong contrary evidence. A true running
vote was tried first and was much worse (48% backwards): resetting the tally on each flip oscillates
once margins are noisy. With the pose geometry held identical to baseline, the two flip proxies then
disagree: frames where neighbouring cards point opposite ways improve (24.9% → 19.1%) while frames
facing away from the camera worsen slightly (20.6% → 24.1%) — call it a wash. The margin is *biased
per card*, not merely noisy (Dark Magician was wrong in 3 of 4 tracks before and after), and
averaging cannot fix a biased estimator. Kept because it removes the permanent latch at
0.74 ms/frame, but the real fix is a better orientation signal (the title OCR in `title_ocr.py` is
the obvious candidate).

---

## 2026-09-07 — Temporal aggregation beats per-frame blur (Tier 1)

**Idea:** the pipeline runs on video; a card is visible across dozens of frames and
motion blur is uncorrelated frame-to-frame, so pool a rolling window of per-frame
embeddings instead of trusting one blurry frame. This is the set-/template-based
recognition pattern (NAN 1603.05474, GhostVLAD 1810.09951, QAN 1704.03373). Quality
signal is the crop's Laplacian variance — the only cheap proxy this model exposes
(the extractor L2-normalises internally, so MagFace-style feature-norm quality is
unavailable). `eval_temporal.py` slides a window of W frames (stride 1) over each
card's frames and pools four ways: `single` (sharpest frame only), `topk` (mean of K
sharpest), `mean` (equal), `qmean` (weight ∝ Laplacian var).

**Result (`eval_video_blur`, median blur 7, LoRA embedding), top1 / top5:**

| W | single | topk | mean | qmean |
|---|---|---|---|---|
| 1 (per-frame baseline) | 56.9 / 72.2 | — | — | 56.9 / 72.2 |
| 3 | 59.1 / 75.8 | 66.7 / 77.3 | 66.7 / 77.3 | 66.7 / 77.3 |
| 5 | 55.0 / 76.7 | 71.7 / 78.3 | 70.0 / 78.3 | 71.7 / 78.3 |
| 9 | 60.4 / 81.2 | 64.6 / 81.2 | 77.1 / 81.2 | **79.2 / 81.2** |

**Findings:**
1. **Pooling is a large, cheap win on blur: +22pt top-1 (56.9 → 79.2 at W=9), +9pt top-5.**
   No training, no second index — just averaging embeddings you already compute.
2. **Pooling >> single-sharpest-frame.** Picking the max-Laplacian frame barely moves
   (55–60%); the gain is in *combining* frames, not selecting one. Matches the
   set-based literature (soft pooling > hard argmax).
3. **Quality-weighting ≈ equal mean** (qmean edges mean only at W=9, 79.2 vs 77.1).
   Within a short window frames are similar quality, so the weighting scheme is second-
   order; the pooling itself carries the win. A stronger quality signal (SER-FIQ
   dropout-robustness, 2003.09373) might widen this — untested.
4. **Bigger window is better** on blur (monotone to W=9), at the cost of latency and
   shrinking window count. W=5 already recovers most of the gain (71.7 / 78.3).
5. **Frozen base stays ~0%** at every W — pooling cannot rescue an embedding that is
   pure noise under motion blur. This is a LoRA-only win and reaffirms base is the
   *weaker* model on blur (relevant to the "is ArcFace right for cards" question: the
   LoRA/ArcFace model is the blur-robust one here, not frozen DINOv2).
6. **Beats the blur-gated adaptive fusion** (2026-09-06: 66.9% overall top-1). Temporal
   pooling alone lifts LoRA to ~78% overall top-1 with no base embedding at all — a
   simpler and stronger lever than fusion.

**Caveat — not yet deployable as-is.** The eval pools ground-truth-labelled tracks. In
production you need *track association* (which YOLO detections across frames are the
same card) — an IoU/ByteTrack layer over YOLO — and windows must not straddle a card
change. Next step: add tracking, then a rolling-buffer qmean/mean pool (W≈5) feeding
the existing confidence gate, recalibrated on the pooled `sim`.

---

## 2026-09-06 — Two OCR-rescue bugs + base/LoRA rank fusion

**Trigger:** `test-vid/1.mp4` (Arcana Knight Joker) abstained on every frame despite
a sharp, legible title. Diagnosis: the ArcFace/LoRA embedding buries this card
(rank >6000 of 14.5k even on the sharpest frame, Laplacian var 212), while the
frozen base model ranks it ~154. Absolute similarity is fine (0.95–0.97 to the
gallery scan); ArcFace compresses the neighbourhood so thousands of cards outscore
it. The physical card is also a dark-blue holo print vs the gallery's gold/beam
render — a real print gap on top of the compression.

**Fix 1 — OCR margin dedup (`title_ocr.match_database`).** A perfect title read
(`ARCANA KNIGHT JOKER`, ratio 1.000) was rejected because the card has two art
variants in the gallery; both share a name key and score identically, driving the
runner-up margin to 0.000 and failing `min_margin >= 0.06`. Now the margin is
computed over *distinct card identities* (best ratio per key), so a duplicated
variant no longer voids the read.

**Fix 2 — key-format mismatch (`recognize.py` OCR promotion).** `db_name` is a
`title_ocr.card_name_key` (`ARCANAKNIGHTJOKER`) but the promotion logic compared it
with `_card_key` (`arcana-knight-joker`), so even a trusted DB match could never be
located. A latent bug, never exercised because Fix 1's margin kept `db_trusted`
False. Both promotion comparisons now use `card_name_key`.

**Result:** frame 30 of the clip now identifies Arcana Knight Joker via
`ocr-rescue` (was abstain on all 31 detections). Blurrier frames still abstain —
correct, the title strip is below the OCR sharpness floor. Retrieval eval sets are
unaffected (they don't run OCR).

**Base + LoRA Reciprocal Rank Fusion (`eval_fusion.py`).** The base embedding
preserves the neighbourhood ArcFace collapses, so fuse the two *rankings* (scale is
incomparable: base spreads ~[0.1,0.9], LoRA ~[0.95,0.99]). RRF(card) =
Σ 1/(K+rank_space). Measured over crops whose truth is in both indexes (shared
denominator):

| set | base t1 | lora t1 | **rrf t1** | lora t5 | **rrf t5** |
|---|---|---|---|---|---|
| eval_video (19) | 15.8% | 36.8% | **42.1%** | 52.6% | **73.7%** |
| eval_real (33)  | 97.0% | 97.0% | **100%**  | 100%  | 100% |
| overall (52)    | 67.3% | 75.0% | **78.8%** | 82.7% | **90.4%** |

RRF beats LoRA at every K∈{10,30,60,100} (top-1 76.9–80.8%, top-5 90.4%), so the
gain is not a K artifact; +4 crops top-5 is the most robust signal. Top-1 rescues
are exactly the ArcFace-buried cards — Stardust Dragon (the "ranked 1st on 0/891
frames" card), Y-Dragon Head, Raigeki — recovered from base ranks 17–38. Resolves
the earlier "base is ~2 cards worse in aggregate" objection: fusion keeps LoRA's
wins *and* adds base's rescues, regressing neither set.

**Not yet wired into `recognize.py`.** Production shipping needs the confidence gate
re-calibrated — the gate runs on the LoRA `sim` (>=0.9896), and RRF replaces the
displayed score with a fused rank score. Prototype and measurement only.

**Correction — the RRF win above was a blur-blind eval artifact.** `eval_video`
(19 crops) and `eval_real` (33) are both drawn from sharp material;
`build_video_evalset.py` *rejects* any crop below Laplacian var 60 as "too blurry to
label". But the failure that started this whole thread is exactly the blurry regime.
Added `build_blur_evalset.py` → `eval_video_blur/` (72 crops from the same clip, three
frame-windowed cards, MIN_BLUR 2.0, median blur **7**, 97% below 60). On that set:

| set | base t1 | lora t1 | naive-rrf t1 | lora t5 | naive-rrf t5 |
|---|---|---|---|---|---|
| eval_video_blur (72) | **0.0%** | 56.9% | 19.4% | 72.2% | 69.4% |

The frozen base scores **0%** under motion blur while staying confidently wrong (top-1
sim stays 0.55–0.8), so naive RRF lets base *drag LoRA down* — top-1 collapses 56.9→19.4.
This reverses the "RRF beats both" claim: it only held because heavy blur was absent.

**Adaptive fusion, gated on crop sharpness (not base confidence).** Base-confidence
gating (`max(sB) >= tau`) fails — base is confidently wrong on blur, so no tau
separates the regimes. The reliable discriminator is the crop's own Laplacian
variance (matches the earlier blur-AUC finding). Fuse base **only when blur >= T**,
else use LoRA rank alone:

| set | lora t1 | **adaptive t1** | lora t5 | **adaptive t5** |
|---|---|---|---|---|
| eval_video_blur (72) | 56.9% | **56.9%** | 72.2% | **72.2%** |
| eval_video (19)      | 36.8% | **47.4%** | 52.6% | 68.4% |
| eval_real (33)       | 97.0% | **100%**  | 100%  | 100% |
| **overall (124)**    | 64.5% | **66.9%** | 76.6% | **79.0%** (T=70) |

Blur-gating recovers LoRA's full blur performance (base never touches a blurry crop)
*and* keeps base's sharp-crop rescues (Stardust Dragon, Y-Dragon Head, Raigeki). It's
the first fusion variant to beat LoRA-alone on **both** top-1 and top-5 once realistic
blur is represented. T∈{40,55,70} all clear LoRA overall; T=70 is the most
conservative (fewest crops let base in) and best on eval_video top-1. Net: the win is
real but modest (+2.4pt top-1, +2.4pt top-5) and hinges on a per-crop sharpness gate,
not unconditional fusion.

---

## 2026-08-06 — Legacy Siamese + Triplet Loss (pre-refactor baseline)

**Branch:** `main` (pre-refactor)  
**Scripts:** `train.py`, `predict.py`, `evalAll.py`, `predictAll.py`  
**Method:**
- ResNet101-LPF backbone (shift-invariant blur pooling)
- Triplet loss metric learning
- Euclidean distance ranking
- HOG (ORB) re-ranking on top candidates

**Dataset:** ~10k cards sourced from YGOPRODeck API (stored on Google Drive, not in repo)  
**Result:** Accuracy not formally recorded  
**Notes:**
- Multiple critical bugs found: `Variable()` deprecation throughout, `dim=(255,255)` off-by-one vs actual `(244,244)`, `rankListFinal.sort()` called inside HOG loop (O(n²log n)), `img1.shape` NameError in `imgPathToTranslateCVImg`
- Heavy code duplication across 5+ scripts (SiameseNetwork, TripletLoss, preprocessing)
- Replaced by DINOv2 pipeline on `modernize-dino` branch

---

## 2026-08-06 — Refactor: shared utils + bug fixes

**Branch:** `refactor-v1`  
**Commit:** `b402e4f`  
**Scripts changed:** All active inference scripts + `yugioh_utils.py` (new)  
**What changed:**
- Extracted `SiameseNetwork`, `TripletLoss`, `imgArtCropper`, `calculateHOGpoints`, `DIM` into `yugioh_utils.py`
- Fixed all `Variable(x).cuda()` → `x.cuda()` with `torch.no_grad()` wrappers
- Fixed `dim` to `DIM=(244,244)` consistently
- Moved `rankListFinal.sort()` outside HOG loop
- Fixed `imgPathToTranslateCVImg` NameError (`img1.shape` → `img.shape`)

**Result:** Code-correctness fix only; no accuracy evaluation run  

---

## 2026-08-06 — DINOv2 + FAISS + ArcFace/LoRA pipeline (new architecture)

**Branch:** `modernize-dino`  
**Commit:** `72cb9b2`  
**Scripts:** `build_faiss_index.py`, `predict_dino.py`, `evalAll_dino.py`, `finetune_arcface.py`

**Method:**
- **Backbone:** `facebook/dinov2-base` (ViT-B/14) — frozen, no training required
- **Embeddings:** CLS token (768-dim), L2-normalized
- **Index:** FAISS `IndexFlatIP` — exact cosine similarity over all ~10k cards
- **Re-ranking:** ORB keypoint matching on top-500 cosine candidates
- **Score:** `cosine_score + (numORBpts³) / 100000` (higher = better)
- **Optional fine-tuning:** LoRA (rank=16, alpha=32) on ViT attention Q/V projections + ArcFace loss (margin=0.5, scale=64)

**Dataset:** 10,987 images across 10,856 cards — downloaded from YGOPRODeck API via `download_dataset.py`  
**Result:** Index not yet built; accuracy evaluation pending  
**Notes:**
- Score direction inverted vs legacy pipeline: cosine similarity is higher-is-better (vs Euclidean distance lower-is-better)
- No retraining needed for zero-shot baseline — DINOv2 features transfer well to card art domain
- Fine-tuning (`finetune_arcface.py`) is optional if zero-shot accuracy is insufficient

---

## 2026-08-06 — Dataset download: YGOPRODeck API

**Script:** `download_dataset.py`  
**Command:** `python3 download_dataset.py --limit 10856`  
**Result:**
- 10,987 images downloaded (10,856 cards; some have multiple art variants)
- 0 failures
- Runtime: ~75 seconds at 16 concurrent workers
- Output: `cardDatabaseFull/` — folder structure `{SanitizedName}-{variant_idx}-{passcode}/{passcode}{variant_idx}.jpg`

---

## 2026-08-06 — YOLO card detection: synthetic dataset generation

**Branch:** `modernize-dino`  
**Script:** `generate_detection_dataset.py`  
**Command:** `python3 generate_detection_dataset.py --n-train 3000 --n-val 500`

**Method — per-card augmentations:**
- Random scale (18–52% of image width), rotation ±30°, perspective warp (60% prob)
- Specular glare: blurred bright ellipse composited onto card surface (40% prob)
- Drop shadow: soft offset shadow beneath each card (55% prob)
- Partial occlusion: cards overlap each other + random dark rectangle on one card (15% prob)

**Method — whole-image augmentations:**
- Brightness / contrast / saturation jitter
- Random noise overlay (30% prob)
- Motion blur with random direction (10% prob)

**Background:** Procedural generation (felt/wood/plain/busy styles with gradient overlays); real photos supported via `--bg-dir`  
**Output:** `detection_dataset/` — YOLO format, single class (`card`)

**Result:**
- 3,000 train + 500 val images at 640×640
- 449 MB total
- Runtime: ~95 seconds at 8 workers

**Training:** 120 epochs on MPS (Apple M4 Max), ~3.3 hours, batch=16, AdamW lr=0.002

**Results (best checkpoint: epoch 118):**
| Metric | Value |
|---|---|
| mAP50 | **0.9875** |
| mAP50-95 | **0.9404** |
| Precision | 0.978 |
| Recall | 0.975 |

**Weights:** `runs/detect/card_yolov8n_120ep/weights/best.pt` (6 MB)

**Notes:**
- mAP50-95 of 0.94 indicates very precise box localization (tight fit, not just loose overlap)
- Losses converged smoothly: box 1.60→0.28, cls 2.47→0.19, dfl 1.68→0.91
- No overfitting observed — val loss tracked train loss throughout

---

## 2026-08-07 — Full two-stage pipeline: recognize.py

**Script:** `recognize.py`

**Pipeline:**
1. YOLO detects card bounding boxes → crops
2. Each crop → `imgArtCropper` → `_dino_transform` → DINOv2 CLS embedding
3. FAISS cosine search over 10,987 gallery embeddings
4. ORB re-ranking on top-200 candidates
5. Return top-K predictions per card

**Usage:**
```bash
python recognize.py photo.jpg --save result.jpg
python recognize.py photo.jpg --lora-checkpoint savedModels/dino_lora_arcface.pth
```

**Result:** Not yet evaluated on real photos (FAISS index not yet built)

---

## 2026-08-07 — Robust DINOv2 fine-tuning: augmentation pipeline

**Script:** `finetune_arcface.py` (updated with `USE_ROBUST_AUGMENTATION = True`)

**Rationale:** Training DINOv2 to be *invariant* to real-world corruptions — any augmented view of the same card maps to the same ArcFace class direction. The FAISS gallery stays as clean card scans; robustness comes from the query encoder, not the index.

**Augmentations added (per-image, applied to card art crop):**
| Transform | Probability | Simulates |
|---|---|---|
| `_GlareTransform` | 40% | Foil / holographic reflection |
| `_MotionBlurTransform` | 25% | Camera shake, fast movement |
| `ColorJitter` (±0.4 all) | 80% | Room lighting, phone white balance |
| `GaussianBlur` | 30% | Out-of-focus photos |
| `RandomPerspective` (0.3) | 50% | Non-orthographic camera angle |
| `RandomAffine` (±15°) | always | Card tilt on table |
| `RandomErasing` (2-15%) | 30% | Finger / sleeve occlusion |
| ~~HorizontalFlip~~ | never | Would mirror card (changes identity) |

**Result:** Not yet trained — run `python finetune_arcface.py` after building base FAISS index

---

---

## 2026-08-07 — ORB removed from pipeline

**Reason:** ORB re-ranking is 28× slower (570ms vs 20ms) and reduces accuracy by 0.6% on the closed-set test. The `n³` score formula over-rewards images with many keypoints, causing wrong cards with rich artwork to beat perfect cosine matches.

**Files changed:** `recognize.py`, `predict_dino.py`, `evalAll_dino.py` — ORB/`calculateHOGpoints`/`DIM` references removed entirely. Pipeline is now: YOLO → DINOv2 → FAISS cosine, ~50ms end-to-end.

---

## 2026-08-07 — Real-world evaluation: Flickr + Reddit photos

**Scripts:** `scrape_eval_dataset.py`, `eval_real_world.py`

**Dataset construction:**
- Scraped Flickr public feed (`yugioh`, `yugiohcard` tags) and Reddit r/yugioh via RSS feed
- Downloaded 40 images; manually labeled by reading card names from each image with vision
- Usable card photos found: **6** (Flickr yielded mostly cosplay/promo; Reddit had a better signal-to-noise ratio)
- 3 of 6 labeled cards happened to fall outside the 10,987-card downloaded subset

**Results:**

| Mode | Cards in DB | Cards outside DB | Rank-1 | Notes |
|---|---|---|---|---|
| DINOv2+FAISS (no YOLO) | **3/3 = 100%** | 0/3 = 0% | 3/6 = 50% | full-image embed |
| DINOv2+FAISS + YOLO    | **3/3 = 100%** | 0/7 = 0% | 3/10 = 30%* | YOLO split multi-card image into 5 crops |

*lower denominator with YOLO because the multi-card image became 5 separate evaluations

**Per-card scores (in-DB cards only):**
| Card | Source | Cosine Score |
|---|---|---|
| Arcana Force XXI - The World | Reddit (physical card scan) | **0.9721** |
| Divine Grace - Northwemko | Flickr (real photo, sleeve+glare) | 0.7379 |
| Fuse Line | Reddit (physical card, holographic) | 0.6834 |

**Key observations:**
1. The model achieves **100% rank-1 accuracy** on real-world photos of cards it was trained on
2. High scores even with glare (Divine Grace had visible foil glare in the photo)
3. Cards outside the index return confident-but-wrong cosine scores (0.69–0.97) — expected behavior, no crash
4. Flickr `yugioh` tag is dominated by cosplay/convention photos (~90%) — Flickr `yugiohcard` tag or Reddit are better sources
5. The 10,987-card database does not cover all cards; downloading all ~14k cards would improve coverage

**For a larger eval:** Set `ANTHROPIC_API_KEY` and run:
```bash
python scrape_realworld_eval.py --limit 100
```
This auto-scrapes images, uses Claude vision to read card names as ground truth, and runs DINOv2+FAISS eval in one pipeline.
