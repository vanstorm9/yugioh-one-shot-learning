# TODO — blur robustness

Tasks tagged by the failure mode they address (see `DIARY.md` 2026-09-21):
- **[A]** Mode A — embedding burial (AKJ, GT rank ~thousands): print-gap + ArcFace compression
- **[B]** Mode B — fine-grained near-tie (YDH/Flute, GT rank 2–9): blur ambiguity
- **[infra]** tooling / deployment plumbing
- **[mat]** overhead playmat domain (`recordings/live_20261208_000505`)

## Playmat domain — fine-tune plan [mat]

Source: `recordings/live_20261208_000505` (60 s, 1080p30, MacBook camera looking down at a zoned
playmat, ~6-10 sleeved / top-loaded face-up cards by the end). Findings:
- Recognised in 1030/1802 frames, but only 1-2 of the face-up cards per frame (e.g. 57 s:
  "Cards: 2 (+11 unclear)"); the rest get "hold steady / move closer". Only 7 distinct labels
  in the whole log.
- The mat's printed card-back zones are detected as `card_back` at conf 0.90-0.96 (14-20 per
  frame). `recognize.py` ignores the class, so each one is embedded and searched, eating the
  31 ms frame budget, and real cards wait their round-robin turn.
- One very large spurious box spans several zones (27 s, 39 s).
- Face-up cards are ~200x280 px, seen from above at an angle, behind sleeve / top-loader glare.
  The b4 LoRA was tuned on broadcast and hand-held close-ups, not this view.
- First ~10 s is camera motion blur with nothing to recognise (expected).

Steps, cheapest first; each is measured before the next starts:
Goals: identify face-up cards; detect real face-down cards as `card_back` while printed mat
zones are not detected at all.

- [x] **0. Don't embed `card_back` detections** (code, not a fine-tune). Show them as
  "face-down", but keep them out of the identity search. Measured with budget off
  (`demo_ar/mat_nobudget`): shown/frame 0.78 -> 5.96, distinct 7 -> 16, and all 7 face-up cards
  at 57 s get named, so starvation was the main cause (accuracy unverified; no ground truth yet).
  The cost is 2-3 fps, so turning the budget off isn't the fix. Printed zones then get false
  names (Raging Cloudian x5342, MST on a white zone). Most of those are class 1, but some
  diamond-art zones come out as class 0 (0.52-0.83), so 0b/3 are still needed.
- [ ] **0b. Printed-zone hard negatives (detector data).** Mass-produce scenes where the
  mat's printed card-back zones are unlabelled background:
  - Real: empty-mat frames from this recording (~33-38 s) plus new photos of the bare mat under
    varied light and angles. Lay cards on the real zones, using hand-marked zone corners instead
    of the procedural "geometry only" grid.
  - Synthetic: print card-back art into `_make_playmat` zones the way mats do it. Use recoloured
    line art multiplied into the mat texture, with no edge, thickness, shadow or sleeve.
    Augment with perspective, blur, colour cast, haze and resampling.
  - Hard positives in the same scenes: real `card_back` (sleeved, shadowed) lying *on* printed
    zones, so the detector learns physical edges and backing colours, not "zone = background".
  - Eval: labelled mat frames. Report printed-zone false positives per frame and real-back recall
    separately. Needs a recording that has real face-down cards on the mat.
- [ ] **1. Eval set.** Record a second playmat session (different card set and lighting) as
  held-out val. Label it with `label_detval.py propose/apply` (detector) plus one card identity
  per track (recognition; DINO top-k proposals, user confirms). This recording becomes train.
- [x] **2. Recognition LoRA round (b5)** — done 2026-12-08: `dino_lora_mat_r1.pth` + `dino_index_b5`.
  Held-out events 80.6% (b4 79.8), WCS whitened frame top-1 80.0% (b4 77.3), eval_real/video 100%,
  mat replay shown/frame 1.94 (b4 1.92), no off-table names. Mat rank check: of 664 gated-out
  frames, 70% had the true card at top-1. Still needs a held-out mat recording before switching
  `live.sh`. Original plan: Cut OBB-warped crops of face-up tracks from this
  recording, with identities confirmed per track. Fine-tune from `dino_lora_broadcast_r3.pth`
  with broadcast replay, as in the b4 round, plus sleeve-glare and top-loader-edge augmentation.
  Re-index and recalibrate the gate. Gates: held-out mat val top-1 improves, and test0/test1 and
  tournament top-1 don't regress (few cards, so the overfitting risk is high).
  Real cards still unnamed with the budget off are the target: camera pans (51 s), hand
  occlusion (51 s; one top-loaded card isn't even boxed), cards in hand or being placed
  (24 s, 42 s), cards cut by the frame edge (44 s, 51 s), and top-loader glare. Cut crops from
  exactly these frames, labelled with the identity the same card gets once it is still.
  Before training, check the true card's rank on these crops: rank 2-9 means tracking (2b)
  may be enough; rank in the thousands means training is needed.
  Augmentation gaps to close first (`finetune_arcface.py` ROBUST_TRANSFORM, `broadcast_aug.py`),
  checked by eye against real crops via `broadcast_aug.py --preview`:
  - Motion blur kernels are 5-11 px (robust) and 3-7 px (broadcast), p 0.20-0.25. Measure
    streak length on the 51 s pan and match it.
  - Glare is one soft additive ellipse. Top-loaders give sharp-edged specular bands that wash
    out whole regions, plus a thick clear border. Neither is modelled.
  - Occlusion is a `RandomErasing` rectangle, not a blurred, skin-toned hand.
  - Truncation: RandomCrop 224/256 cuts ~12%; frame-edge cards lose 30-50%.
  Train with the new augmentation over all cards, plus the real crops via `--extra-jsonl`,
  `--init savedModels/dino_lora_broadcast_r3.pth`.
- [~] **2b. Keep names through camera motion** — tried and reverted: tracks already survive the
  pans (IoU > 0.3 at 20-60 px/frame), so pan compensation changed 0 of 1802 frames. Original note: `--lock` holds a label per track, but a pan
  breaks the tracks, so every card restarts unnamed. Carry identities across the pan
  (re-associate by position relative to other tracks, or a global frame-to-frame homography)
  so a card named while still keeps its name while blurred.
- [ ] **3. Detector round (required).** Train on the 0b data plus this recording via
  `stream_detector_data.py` `WEBCAM` (cam_train, reviewed, printed zones as background) with
  `train_rounds.py`. Promote only if mat printed-zone FPs drop, real-back recall holds, and
  existing real-val AP50 doesn't regress.
- [ ] **AR (not a fine-tune).** `ar_overlay.py` assumes cards held up to the camera
  (model up = -y). Cards flat on a table need up = -z (card normal), or models lie flat.

## Now / next

- [ ] **[A]** Run `diag_confusion.py --ckpt none` on `eval_video_blur` to split Mode A
  into ArcFace-compression vs. print-gap. Expect AKJ ~rank 154 on frozen base; the gap
  between that and the LoRA rank (~3000) is the ArcFace-compression share.
- [ ] **[infra]** Wire temporal pooling into `recognize.py`: add a YOLO tracker
  (IoU / ByteTrack) to associate detections across frames, pool a rolling buffer
  (W≈5, mean or qmean), recalibrate the confidence gate on the pooled `sim`, re-run the
  video end-to-end.
- [ ] **[aug]** Decide the augmentation target: **match** the pooled real distribution, or
  **cover** the union of per-session scales. They conflict — webcam card height varies 2.9×
  between recordings (median 227 → 651 px), so a profile fitted to the pooled mean renders
  ~246 px and cannot serve a 651 px session. Matching minimises drift metrics; covering is
  what a *training* augmenter wants. See `EXPERIMENTS.md` 2026-12-20.
- [ ] **[aug]** Fix the aspect regression in `aug_profiles/pass4/webcam.json`: the tuner drove
  `pad_aniso` to 0.034, so with `pad_jit ∈ [−0.215, 0.010]` side-to-side padding differs by
  under 1% and aspect collapsed back to near-constant (syn 1.314±0.011 vs real 1.419±0.119).
  Floor `pad_aniso` in `SPACE` so aspect variation can't be optimised away — the top-k AUC
  term only covers 5 features and aspect fell outside it on the fit set.
- [ ] **[aug]** Run the recognition A/B. Every number so far is a distribution proxy;
  `--aug-profile webcam,duel,tournament,default` vs the current default is the only verdict
  that counts. Nothing else in this block is worth doing until it says the profiles help.
- [ ] **[data]** Capture more duel footage. The duel bank is **one** recording (531 crops,
  stored as two byte-identical copies), so duel has no out-of-session validation at all.

## Mode B — blur near-tie (rank 2–9)

- [ ] Verify pooling closes Mode B specifically (per-card top-1 for YDH/Flute after
  temporal pooling vs per-frame).
- [ ] Test SER-FIQ (dropout-robustness) quality weighting vs Laplacian weighting for the
  pooling weight — may widen the qmean-vs-mean gap.
- [ ] Try a stronger local-detail feature (patch-token emphasis / higher-res crop) for
  distinguishing same-color lookalikes under blur.

## Mode A — embedding burial (rank thousands)

### Deep investigation (decompose the burial before fixing — do FIRST)
Hypothesis: rank ~3000 is mostly **ArcFace neighborhood compression** (all 88k vectors
in a ~[0.95,0.99] cone, so a 0.02 sim gap = thousands of ranks), **not** 3000 genuinely
similar cards. Note: OCR is a parallel rescue arm and does NOT reorder embedding rank —
the burial only bites on blurry frames where the title is illegible and OCR can't fire.

- [ ] **1. Compression vs print-gap split** — `diag_confusion.py --ckpt none` (frozen
  base). If base ranks AKJ ~154 vs LoRA ~3000, compression is the dominant cause.
- [ ] **2. Similarity-spread analysis** — for one AKJ query, distribution of sims to all
  88k gallery under LoRA vs base; count cards within 0.02 of the top. Proves/refutes the
  "3000 cards in a 0.02 band" story.
- [ ] **3. Print-gap isolation** — embed AKJ's own gallery render as query (expect
  rank #1); then a clean physical blue-holo photo; then a blurry frame. render→clean
  drop = print-gap; clean→blurry drop = blur.
- [ ] **4. Who ranks above it?** — sample the ~3000 higher-scoring cards: random
  (→ compression) or systematically gold/beam/warrior art (→ real feature confusion)?
- [ ] **5. OCR coverage** — fraction of AKJ blur crops with a legible-enough title for
  OCR to fire, to size the embedding-only population that actually needs a rank fix.

### Remedies for the cosine-cone collapse (poor uniformity / dimensional collapse)
Symptom named in the literature: dimensional collapse (arXiv:2110.09348) / neural
collapse (arXiv:2008.08186) — over-training a margin-softmax to closed-set separation
collapses the usable angular range and hurts open-set discriminability. Frozen base
rank ~154 → LoRA/ArcFace rank ~3000 is this. NOTE: monotonic rescaling/temperature
CANNOT fix rank; the fix must change the learned geometry (or whiten, which is
non-monotonic).

- [x] **Diagnostic first (free): PCA-whitening** of existing embeddings, then re-rank AKJ
  (`eval_whiten.py`, Radenović et al. arXiv:1711.02512, 2026-09-22). **BIG recovery →
  signal survived the collapse.** eval_video_blur 56.9→76.4%, AKJ rank median 2996→164
  (best 18), eval_video 36.8→73.7%, eval_real 97→100%; best cfg d=768 p=0.5, no set
  regressed. Retrain is now OPTIONAL not required.
- [ ] **[infra] Deploy whitening (free win, do this regardless of retrain):** fit the
  whitening basis (mean + eigvecs + λ^-0.5 scale) on the gallery once, persist it beside
  the FAISS index, and whiten both gallery rows and query embeddings before search in
  `recognize.py` / index build. Re-run the full eval suite to confirm the +20pt blur gain
  and no real-world regression end-to-end (not just in the diagnostic).
- [x] **Anchor-distillation retrain λ=0.5 (DONE, 2026-09-22):** `finetune_arcface.py`
  `L = L_arc + λ·MSE(f_ft, f_base)`, f_base via PEFT `disable_adapter()`. Converged stably
  to 99.7% held-out (epoch 17). **Result: fixes AKJ burial at source (rank 2996→31, best
  #1) but tanks top-1 precision (blur 56.9→26.4, clean 97→90.9); gallery collapse NOT
  fixed (eff-dim 17→18.7).** λ=0.5 over-anchored. Whitening still required and dominant;
  best config whitened-distill (76.4% blur / 100% clean, AKJ med 57 — marginal edge over
  whitened-LoRA's 164 AKJ). See DIARY 2026-09-22. Checkpoint `dino_lora_arcface_distill.pth`.
- [ ] **λ sweep on anchor distillation (next):** λ=0.5 over-anchored (pulled fine ordering
  to base). Retrain at λ=0.1 and 0.05 to get the AKJ-recall benefit WITHOUT the top-1
  precision loss. Measure raw (pre-whitening) blur top-1 + AKJ rank; the win condition is
  raw blur top-1 ≥ raw LoRA (56.9%) AND AKJ rank ≪ 2996 — i.e. recall gain that's free of
  a precision cost, so whitening then stacks cleanly on top.
- [ ] **Retrain direction: pair/proxy loss + explicit uniformity regularizer.** Replace
  ArcFace-as-sole-objective with Multi-Similarity (arXiv:1904.06627) or Proxy-Anchor
  (arXiv:2003.13911) — these drop the 88k-class margin-softmax that drives collapse and
  generalize to unseen/one-shot classes — PLUS the Wang & Isola uniformity term
  (arXiv:2005.10242) to force spread on the hypersphere. VICReg variance/covariance
  (arXiv:2105.04906) or Barlow-Twins decorrelation (arXiv:2103.03230) are alternative
  addable regularizers.
- [ ] **Best-fit retrain recipe (evidence-ranked, 2026-09-21):**
      (a) **MSE anchor-distillation to frozen base** — L_total = L_arc + λ·‖f_ft − f_base‖²;
          directly prevents the measured 41.5→17 effective-dim collapse while keeping
          discrimination. Highest-value single change.
      (b) **Larger effective batch / cross-batch memory bank** — batch=32 over ~15k
          classes gives near-zero inter-class negatives per step; a prime collapse driver.
      (c) **Sub-center ArcFace** (K=3) — relaxes intra-class; maps to card art variants.
      (d) **Reduce margin/scale** — script already flags s=64/m=0.5 as unstable.
      Instrument every run with: effective dim, AKJ rank, `eval_video_blur` top-1.
- [ ] **If keeping ArcFace:** add the uniformity term, reduce margin (0.5 is aggressive
  over 88k classes), consider AdaFace (arXiv:2204.00964) for degraded crops.
- [ ] ~~Two-stage (base coarse → ArcFace fine) / base+LoRA concat~~ — DEPRIORITIZED:
  both fail on heavy blur (base is 0% on `eval_video_blur`); temporal pooling already
  wins the blur regime. Two-stage may still help Mode A mild-blur frames only.
- [ ] **A/B guardrail:** every candidate must be measured on BOTH `eval_video_blur`
  top-1 (preserve blur robustness — frozen base is 0% on blur) AND AKJ rank. Recovering
  uniformity at the cost of blur robustness is not a win.
- [ ] Add a physical / blue-holo reference image per card to the gallery (revisits the
  `/btw` blur-reference idea, now evidence-backed) and re-measure AKJ rank.
- [ ] Confirm whether the confidence gate still abstains on correct low-margin
  retrievals after the above; recalibrate if so.

## Done

- [x] **[B]** Temporal aggregation prototype — +22pt top-1 on blur (`eval_temporal.py`, 2026-09-07)
- [x] **[infra]** Blur-inclusive eval set (`eval_video_blur`, `build_blur_evalset.py`, 2026-09-06)
- [x] **[infra]** Confusion diagnostic with montages (`diag_confusion.py`, 2026-09-21)
- [x] Fix OCR-rescue margin-dedup + key-format bugs (`title_ocr.py`, `recognize.py`, 2026-09-06)
- [x] Base+LoRA fusion prototype + blur-set reversal analysis (`eval_fusion.py`, 2026-09-06)
- [x] Root-cause diagnosis of the `test-vid/1.mp4` failure (2026-09-06)
