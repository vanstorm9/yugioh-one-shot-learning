# Research Diary — blur robustness

Chronological log of investigations into why the recognizer fails on blurry video and
what moves the needle. Newest entries at the top. Detailed method/results tables live
in `EXPERIMENTS.md`; this is the narrative + decisions.

---

## 2026-09-22 — Anchor-distillation retrain: fixes AKJ burial at source, but λ=0.5 over-anchors

Retrained `finetune_arcface.py` with `L = L_arc + 0.5·MSE(f_ft, f_base)`, f_base via PEFT
`disable_adapter()` (same model, no second copy; MSE on unit vectors = cosine distance).
Converged **stably** to 99.7% held-out retrieval (best epoch 17) — the flat-then-cliff
ArcFace pattern, and it *held* 99.7% for 12 epochs with no late collapse (the anchor
plausibly damped the instability the script warned about). Built a matched aug-5 gallery
index and re-ran the whitening eval + collapse metrics. Results (eval_video_blur, 72 crops):

| model | blur top-1 | blur top-5 | AKJ rank med (best) | eval_real top-1 | gallery eff-dim | cos mean/std |
|---|---|---|---|---|---|---|
| raw LoRA | 56.9% | 72.2% | 2996 | 97.0% | 17.0 | .953/.012 |
| whitened LoRA (d768 p.5) | 76.4% | — | 164 (18) | 100% | — | — |
| raw distill | 26.4% | 75.0% | **31 (1)** | 90.9% | 18.7 | .953/.012 |
| whitened distill (d768 p.5) | 76.4% | 76.4% | 57 (10) | 100% | — | — |

**Honest verdict — distillation at λ=0.5 is NOT a standalone win:**
- It **fixes the Mode-A burial spectacularly at source**: AKJ rank 2996 → **31** (best #1),
  and blur top-5 up 72.2 → 75.0 — recall improved, no whitening needed.
- But it **tanks top-1 precision**: blur 56.9 → 26.4, clean 97.0 → 90.9. The λ=0.5 anchor
  is too tight (kept f_ft within cos≈0.9994 of base all run) — it pulled the fine #1-vs-#2
  ordering toward the frozen base, which has good recall but is ~0% on blur precision.
- **The gallery-geometry collapse was NOT fixed** (eff-dim 17.0 → 18.7, cos unchanged
  0.953/0.012). My hypothesis that MSE distillation re-expands effective dim was **wrong**
  at this λ. The AKJ gain is a *query-side* robustness effect (blurry queries embed more
  base-like), not a uniformity/spread fix — so whitening is still required.
- **Whitening stays the dominant, model-agnostic lever**: both models hit 76.4% blur /
  100% clean after whitening. Best overall config is **whitened distill** — same top-1 as
  whitened LoRA but better AKJ (median 57 vs 164, best 10 vs 18) — a marginal edge for a
  50-min retrain + rebuild.

**Decision:** ship whitening on the existing LoRA index now (free, decisive). Distillation
did not remove the need for whitening; before adopting it, **sweep λ down (0.1, 0.05)** —
the goal is AKJ recall without the top-1 precision loss λ=0.5 caused. Checkpoint kept at
`savedModels/dino_lora_arcface_distill.pth`, index at `dino_index_distill.faiss`.

---

## 2026-09-22 — PCA-whitening recovers the buried ranks: the signal survived the collapse

Ran `eval_whiten.py` (fit whitening on 40k gallery rows, apply to gallery+query, sweep
truncation dim × power). Whitening is non-monotonic, so unlike temperature/rescale it
CAN re-rank — and it did, decisively:

| set | raw LoRA top-1 | whitened top-1 (best cfg) | AKJ rank median |
|---|---|---|---|
| eval_video_blur | 56.9% | **76.4%** (d=768, p=0.5) | 2996 → **164** (best 18) |
| eval_video | 36.8% | **73.7%** | — |
| eval_real | 97.0% | **100%** | — (n/a, 0 AKJ crops) |

Full whitening (p=0.5, no truncation) won; no set regressed. This is the diagnostic
verdict we wanted: **the discriminative signal survived the collapse.** ArcFace squashed
the *variance* of live directions into the [0.95,0.99] cone (participation-ratio dim
41.5→17), but it did not destroy the axes — re-inflating each PCA axis by λ^-0.5 pulls
AKJ from rank ~3000 back to ~160. Because the structure is recoverable post-hoc, a full
retrain is **optional, not required**; whitening is a free, training-free win that can be
applied to the existing index today, and a retrain (anchor distillation) would stack on
top by preventing the squash at source rather than undoing it.

**Decision:** (1) whitening is deployable now — fit on the gallery, store the basis, whiten
gallery + query before FAISS. (2) Still run the anchor-distillation retrain as the
source-level fix (below); measure whether it removes the need for post-hoc whitening.

---

## 2026-09-21 — Collapse quantified: LoRA/ArcFace halved the effective dimensionality

Measured inter-class geometry on 2500 distinct cards, frozen base vs LoRA/ArcFace:

| | inter-class cos mean | std | effective dim (participation ratio) |
|---|---|---|---|
| frozen base | 0.650 | 0.099 | 41.5 / 768 |
| LoRA/ArcFace | 0.953 | 0.012 | 17.0 / 768 |

The razor-thin cone is real and measured: LoRA squeezed inter-class spread 8× tighter
and more than halved effective dimensionality (41.5 → 17). This is literal dimensional
collapse (arXiv:2110.09348), not a metaphor. NB: base mean cosine is 0.65 not ~0 —
DINOv2 is intrinsically anisotropic — so the diagnostic signal is std/effective-dim,
not the mean.

**Training hyperparameters (`finetune_arcface.py`):** scale=64, margin=0.5 (both
aggressive), **batch=32** over ~15k classes (→ near-zero inter-class negatives per step,
a prime collapse driver), LR 1e-4 AdamW wd 1e-4 cosine, 30 epochs, LoRA r=16/α=32 on
query+value. The script itself flags s=64/m=0.5 as unstable (epoch-11 −52.7pp vs
epoch-29 +9.6pp; two runs 13.4pp apart).

**Decision on remedies (evidence-ranked):** best-fit retrain = MSE anchor-distillation
to frozen base + larger effective batch / memory bank + sub-center ArcFace with smaller
margin. Two-stage retrieval and base+LoRA concat both FAIL on heavy blur (base is 0%
there) — already superseded by temporal pooling for the blur regime. PCA-whitening
diagnostic first: effective-dim 17 means residual structure remains to re-expand.

---

## 2026-09-21 — Confusion diagnostic: two distinct failure modes found

Built `diag_confusion.py` to render, per blurry crop where top-1 is wrong, a montage
of `[query crop | ground-truth art | predicted art]` with similarities, GT rank, blur,
and the confidence deficit. Ran on `eval_video_blur` (72 crops, LoRA embedding).

**The failures split cleanly into two modes that need different fixes:**

- **Mode A — embedding burial (Arcana Knight Joker, 17/17 missed).** GT similarity is
  fine (~0.96) but its **rank is 2500–5000** — buried under thousands of cards in
  ArcFace's compressed [0.95, 0.99] band. Montage shows the cause: the physical AKJ is
  a **dark blue-holo print**, but the gallery reference is a bright gold/beam render, so
  a purple card (Ib the World Chalice Justiciar) matches the query's tone better than
  AKJ's own reference. **Not blur-driven** (blur=41, mild). Root cause = print-gap +
  ArcFace neighborhood compression.
- **Mode B — fine-grained near-tie (Y-Dragon Head 9/41, Flute 5/14).** GT sits at
  **rank 2–9**, losing by only **+0.001 to +0.006**. Montage: a heavily blurred (blur=5)
  red dragon where GT and the predicted lookalike are *both* red monsters — genuinely
  ambiguous under that much blur. This is the real blur-induced confusion, and it's
  what temporal pooling already fixed (averaging breaks the near-tie).

**Decision:** treat A and B as separate tracks. B → pooling / local-detail features.
A → print-gap fix (add physical/holo reference) and/or a retrain that stops ArcFace
compression. Next: run `diag_confusion.py --ckpt none` to split Mode A into its
ArcFace-compression vs. print-gap components (expect AKJ ~rank 154 on frozen base).

---

## 2026-09-07 — Temporal aggregation is the biggest lever (Tier 1)

Acted on the "we're on video, not single frames" insight. Built `eval_temporal.py`:
rolling window of W frames per card, pooled four ways (single-sharpest, top-k,
equal mean, sharpness-weighted qmean).

**Result (eval_video_blur, LoRA): +22pt top-1 (56.9 → 79.2% at W=9), +9pt top-5, no
training, no second index.** Key sub-findings: pooling >> picking the sharpest frame
(the win is in *combining*); quality-weighting ≈ equal mean (second-order); frozen base
stays ~0% at every W (pooling can't rescue noise). Beats the blur-gated fusion (66.9%)
and is simpler. Not yet deployable — needs a YOLO tracker to associate detections into
a rolling buffer, plus gate recalibration on the pooled sim.

**Also settled the "is ArcFace right for cards?" question, partially:** ArcFace isn't
face-specific (it wins landmark/product retrieval too), but the project's own evidence
(neighborhood compression, buried cards) is a real strike against it *here*. Frozen base
is the *weaker* model on blur, so LoRA stays. A contrastive-consistency retrain may beat
ArcFace but is untested.

---

## 2026-09-06 — Fusion is regime-dependent; OCR-rescue bugs fixed

- Fixed two coupled OCR-rescue bugs (margin-dedup over card identities; key-format
  mismatch in promotion). Frame 30 of the clip now IDs Arcana Knight Joker via OCR.
- Prototyped base+LoRA Reciprocal Rank Fusion (`eval_fusion.py`). Initial "RRF beats
  both" result was an **artifact of an eval set with no heavy blur**. After adding
  `eval_video_blur` (median blur 7), naive RRF *regressed* LoRA on blur (base scores 0%
  and drags the ranking down). Blur-gated adaptive fusion (fuse base only when crop
  Laplacian var ≥ T) recovered it: overall top-1 66.9% vs LoRA 64.5% — a modest,
  sharpness-gated win. Later superseded by temporal pooling.

---

## 2026-09-06 — Root-cause diagnosis of the video failure

`test-vid/1.mp4` abstained on every frame despite legible art/text. Diagnosis: the clip
pans across **three** cards (AKJ, Y-Dragon Head, Flute), and the failures were a mix of
(1) ArcFace/LoRA burying AKJ, (2) a print gap (gold render vs blue-holo physical card),
(3) OCR-rescue disabled by two bugs, (4) the confidence gate too strict, abstaining on
*correct* Y-Dragon Head / Flute retrievals. Built `build_blur_evalset.py` to capture the
light/motion-blur regime the original builder discards (rejects blur < 60).
