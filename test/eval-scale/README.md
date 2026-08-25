# Does training the embedding help?

**Short answer: it improves ranking substantially, but degrades the confidence
calibration the rest of the pipeline depends on, and end-to-end it is currently a
net regression. Do not ship it yet.**

```bash
# powered synthetic A/B (any checkpoint)
python3 test_scaled_eval.py --n 1200 --distractors 5000 --lora /abs/path/ckpt.pth

# the honest generalisation test (needs a --holdout-frac checkpoint)
python3 test_holdout_generalisation.py --lora /abs/path/dino_lora_holdout.pth
```

---

## Two earlier verdicts, both wrong

**"ArcFace does not help"** rested on 40/52 vs 39/52 — a *one sample* difference,
95% CIs [63.9, 86.3] vs [61.8, 84.8]. One sample is worth 1.9pp at n=52, and
detecting a 5pp change at ~80% power needs ~1100 per arm. Not supported.

**"ArcFace gives +61.4pp"** came from degrading the very scans ArcFace trained on.
It has a 14,692×768 prototype matrix, one row per training image, so that
measured memorisation. The diagnostic:

| severity | degraded scans (trained on) | real photos (unseen) |
|---|---|---|
| 3 | **+61.4pp** | **−3.0pp** |
| 4 | +48.1pp | +18.2pp |

## The correct experiment

`finetune_arcface.py --holdout-frac 0.2` withholds whole **cards**. Held-out cards
have no ArcFace prototype, but retrieval uses the embedding rather than the
classifier head, so they can still be ranked — the actual one-shot question.
Trained on 11,754 cards, evaluated on 2,938 withheld.

| severity | n | base | lora | delta | significant |
|---|---|---|---|---|---|
| 0 | 2000 | 100.0% | 100.0% | +0.0pp | no |
| 1 | 2000 | 99.9% | 99.9% | +0.0pp | no |
| 2 | 2000 | 98.3% | 99.7% | +1.4pp | yes |
| **3** | 2000 | **42.0%** | **96.2%** | **+54.3pp** | yes |
| 4 | 2000 | 1.4% | 19.8% | +18.4pp | yes |

**So the fine-tune does generalise**, and on real photographs too — full 88k
index, `eval_video` **15.8% → 36.8%**, median rank of the truth **45 → 6**.

## But training is unstable

| checkpoint | eval_video | eval_real | overall (mini-index) |
|---|---|---|---|
| base (frozen) | 36.8% | 100.0% | 76.9% |
| full-DB LoRA (14,692 classes) | 31.6% | 97.0% | **73.1%** |
| holdout LoRA (11,754 classes) | 63.2% | 100.0% | **86.5%** |

Two runs with near-identical hyperparameters, **13.4pp apart**. Within the holdout
run, the epoch-11 checkpoint scored **−52.7pp** against frozen DINOv2 while epoch
29 scored **+9.6pp**. The trainer saved the *last* epoch, making the outcome close
to a coin flip.

Fixed: `validate()` now scores held-out retrieval every epoch and only the best
checkpoint is kept (~10s per 190s epoch).

## Why it is still a net regression

ArcFace crushes the similarity distribution toward 1.0:

| | correct: sim / margin | wrong: sim / margin |
|---|---|---|
| base | 0.908 / 0.0779 | 0.665 / 0.0051 |
| lora | **0.996 / 0.0074** | **0.986 / 0.0010** |

Base separates correct from wrong by **0.243** in similarity; LoRA by **0.010**.
Consequences, all measured:

| | base | lora |
|---|---|---|
| stage-1 top-1 | 67.3% | **75.0%** |
| post-OCR top-1 | 69.2% | 71.2% |
| AUC(margin) as a gate signal | **0.995** | 0.895 |
| best 100%-precision gate | shows **36/52 (69%)** | shows 32/52 (62%) |

Three things break at once:

1. **The `sim >= 0.70` gate arm becomes a no-op** — every LoRA similarity is
   ≥0.985, so it filters nothing.
2. **The `margin >= 0.027` arm rejects nearly everything** — correct answers only
   have margin ~0.0074. With the shipped thresholds, abstention went 32.7% → 53.8%
   and `eval_video` to 100% abstain.
3. **The OCR blend inverts.** `0.8*sim + 0.2*ratio` assumed base-like spread in
   `sim`; under LoRA `sim` is nearly constant so the ratio term dominates,
   effectively becoming near-pure OCR. Stage-1 75.0% drops to 71.2% post-OCR —
   OCR *hurts* under LoRA, where it *helped* under base.

Every downstream constant is implicitly tied to the base embedding's scale.

## What to do next

The ranking gain is real and worth capturing, but it needs **scale-invariant
confidence** before it can ship:

- replace absolute `sim`/`margin` with rank- or z-score-based confidence, or fit a
  calibration (Platt/temperature) per embedding so thresholds become portable
- re-tune `title_alpha` for the new similarity spread rather than reusing 0.8
- consider a lower ArcFace `scale` (currently 64) to keep more angular spread
- run 2–3 seeds with the new checkpoint selection before trusting any single run

Until then the shipped default stays the **frozen base index**, which wins
end-to-end (36/52 vs 32/52 shown at 100% precision).

## Caveats

- Synthetic corruption is not the real domain gap: the true card is always a clean
  index row, so absolute numbers are optimistic. It is valid for *comparing* two
  embeddings under identical treatment, which is the question here.
- The corruption ladder resembles the training augmentation in kind (blur,
  perspective, glare, jitter), so the +54.3pp overstates what to expect on real
  captures. The real-photo figure (15.8% → 36.8%) is the trustworthy one.
- `eval_video` is 19 crops dominated by one blurry pan; `eval_real` is 33 crops
  over 10 cards. The synthetic arm carries the statistical weight.
