# Calibrating the gate so a better embedding can actually ship

**Problem.** The fine-tuned embedding ranked better (`eval_video` 15.8% → 36.8%,
truth's median rank 45 → 6) but was a *net regression* end-to-end, because every
downstream constant was tuned against the frozen embedding's similarity scale.

**Outcome.** With per-index calibration the fine-tune now ships and wins:

| video-level, 149 frames | shown | correct | precision |
|---|---|---|---|
| frozen base (`sim` AND `margin`) | 8 | 5 | 62.5% |
| **LoRA/ArcFace (`sim`)** | **30** | **19** | **63.3%** |

Same precision, ~4× the useful output.

```bash
python3 test_scale_invariant_conf.py
```

---

## What actually broke

ArcFace crushes similarities toward 1.0:

| | correct: sim / margin | wrong: sim / margin |
|---|---|---|
| frozen | 0.908 / 0.0779 | 0.665 / 0.0051 |
| arcface | 0.996 / 0.0074 | 0.986 / 0.0010 |

Three failures at once, all from the same cause:

1. `sim >= 0.70` became a **no-op** (every ArcFace similarity ≥0.985).
2. `margin >= 0.027` **rejected almost everything** (correct margins ~0.0074) —
   abstention went 32.7% → 53.8%, `eval_video` to 100% abstain.
3. The `0.8*sim + 0.2*ratio` OCR blend **inverted**: with `sim` near-constant the
   OCR term dominated and accuracy *dropped* 75.0% → 71.2%, where under the
   frozen embedding OCR *raised* 67.3% → 69.2%.

## Fix 1 — normalise the OCR blend within the candidate list

Blend against `snorm = (s - s_K) / (s_1 - s_K)` instead of raw similarity, so
`alpha` means the same thing in any embedding space. One value now works for both:

| alpha | frozen top-1 | arcface top-1 |
|---|---|---|
| 1.0 (no OCR) | 67.3% | 75.0% |
| **0.6** | **69.2%** | **76.9%** |
| 0.0 (pure OCR) | 65.4% | 71.2% |

OCR helps both embeddings again.

## Fix 2 — the gate signal is a property of the embedding

I expected a single scale-free signal to work everywhere. It does not, and the
AUCs explain why:

| signal | frozen | arcface |
|---|---|---|
| sim | 0.966 | **0.974** |
| margin | **0.995** | 0.895 |
| gap_ratio | 0.965 | 0.872 |
| margin_z | 0.973 | 0.876 |
| softmax_p | 0.976 | 0.911 |

ArcFace compresses the neighbourhood, so *every* margin-derived signal degrades —
scale-invariance cannot recover information that is no longer there. But `sim`
gets slightly **better**. So the right choice differs per embedding:

- frozen: `sim >= 0.70 AND margin >= 0.027` (a conjunction: `sim` rejects
  "nothing looks like this", `margin` rejects "many things look equally like
  this"; either alone gives under 10% precision on real video, together 62.5%)
- arcface: `sim >= 0.9896` alone

A portable single threshold *is* achievable — `gap_ratio >= 0.509` holds 100%
in-sample precision on both, showing 33/52 each — but it is worse than letting
each embedding use its own signal (35/52 and 37/52).

## How it is stored

Calibration lives next to the index, since it belongs to the embedding that built
it: `<index>.faiss.calib.json`

```json
{ "conditions": [{"signal": "sim", "threshold": 0.9896}], "alpha": 0.6 }
```

`CardRecognizer` reads it automatically. `conditions` is a conjunction, so the
frozen config expresses two clauses and the ArcFace one expresses a single clause.
Switching index and checkpoint together switches the calibration with them.

## Honesty about the numbers

- **In-sample fitting was optimistic.** 2-fold cross-validation on the 52 labelled
  crops gives held-out precision **97.2%** (frozen) and **97.4%** (arcface), not
  the 100% that fitting on all 52 suggests.
- **52 crops is a small calibration set**, and it is made of tight eval crops
  rather than YOLO-derived boxes. That mismatch bit once already: the crop-level
  numbers looked fine while a single video frame abstained on a card the frozen
  config identified. The video-level measurement above is the one to trust.
- **One training run.** The checkpoint instability documented in
  `test/eval-scale/` is unaddressed here — these thresholds are calibrated for
  *this* checkpoint and must be refit for any new one.

## Refitting after a retrain

1. Rebuild the index with the new checkpoint (`build_faiss_index.py --lora-checkpoint`).
2. Run `test_scale_invariant_conf.py` to get signal, threshold and alpha.
3. Write them to `<new_index>.faiss.calib.json`.
4. Confirm at video level, not just on crops — that is where the crop-fitted
   threshold was previously too strict.
