# Hybrid: retrieval narrows → OCR resolves → gate abstains

**Question.** Can we combine the strategies on the table — Track 1's quality
gate, Track 2's cluster/hard-negative idea, and the title-strip proposal — into
one design, and how effective is each part?

**Answer.** The hybrid is worth building, but only one of its parts does real
work, and it is not the part that was proposed. Concretely:

| set | before | after hybrid |
|---|---|---|
| `eval_real` (reasonably framed) | 97.0% | **100.0%** |
| `eval_video` (blurry clip) | 15.8% | **15.8%** (unchanged) |
| with Track-1 gate applied | — | **100% precision, 38.5% abstention** |

Run in order:

```bash
python3 test1_rectify_and_legibility.py     # is a legible title obtainable?
python3 test2_title_rerank.py               # DINO-embedding reranker  -> fails
python3 test3_ocr_hybrid.py                 # OCR reranker            -> works
```

Requires `tesseract` + `pytesseract` for test 3.

---

## Effectiveness analysis, done first

A stage-2 reranker cannot exceed **stage-1 recall@K** — if the truth is absent
from the candidate list, stage 2 can only pick a confident wrong answer. Measured
(`results/recall_at_k.json`):

| K | `eval_real` ceiling | `eval_video` ceiling |
|---|---|---|
| 1 | 97% | 16% |
| 3 | **100%** | 16% |
| 5 | 100% | 16% |
| 20 | 100% | 26% |
| 50 | 100% | 53% |
| 200 | 100% | 68% |
| 400 | 100% | **100%** |

Two things follow. On `eval_real` a reranker over just top-3 has a 100% ceiling —
cheap and worth doing. On `eval_video` the ceiling is 16% until K≈50, and only
reaches 100% at K≈400. So the blurry clip is *not* hopeless in principle: the
truth is in the top 400 for every crop. Whether that is reachable depends
entirely on stage 2 having information stage 1 lacks.

## Test 1 — is a legible title obtainable? (`test1_rectify_and_legibility.py`)

The premise is that whole-card resizing to 224×224 destroys the name: an 813×1185
scan has a ~602×83 title strip, which becomes roughly 170×15. So we rectify the
card and re-crop the title at full resolution.

| set | crop W×H | effective title W×H | strip Laplacian | crop Laplacian |
|---|---|---|---|---|
| database scan | 813×1185 | 602×83 | 245–2002 | — |
| `eval_real` | 707×1006 | 523×70 | **195** | 1322 |
| `eval_video` | 473×618 | 350×43 | **3** | 83 |

Rectification method found:

| set | quad | rotrect | passthrough |
|---|---|---|---|
| `eval_real` | 28 | 3 | 2 |
| `eval_video` | 5 | 3 | **11** |

`results/titles_eval_real.png` shows crisply readable names — "DARK MAGICIAN",
"MONSTER REBORN REBORN", "POT OF GREED". `results/titles_eval_video.png` shows
the Flute title readable and **every Stardust strip blank** (Laplacian 0–3).

Two independent failures on the blurry clip: rectification fails on 11/19 crops
(so the strip slices the wrong pixels), and where it succeeds the region is
washed out anyway.

**Note the correlation:** the one card whose title is legible (Flute of Summoning
Dragon) is exactly the one card that already classified correctly. The title
signal is present precisely where it is not needed and absent where it is.

## Test 2 — DINO-embedding reranker (`test2_title_rerank.py`)

Score `alpha * whole_card_sim + (1-alpha) * title_strip_embedding_sim`.
`alpha=1.0` reproduces the baseline, as a control.

| set | a=1.0 | a=0.8 | a=0.7 | a=0.5 | a=0.0 |
|---|---|---|---|---|---|
| `eval_real` (K=10) | 97.0% | 97.0% | 93.9% | 90.9% | 51.5% |
| `eval_video` (K=10) | 15.8% | 15.8% | 15.8% | 15.8% | 10.5% |

Conditioned on legible titles (strip Laplacian ≥ 100): baseline 96.0%, reranked
**92.0%** — it actively hurts.

**This is a statement about the reader, not the information.** The strips are
plainly readable by eye; DINOv2 encodes texture and layout, not glyph identity,
so its embedding of "MONSTER REBORN" is dominated by teal background and
general text-ness rather than the words. Reranking on it adds noise.

## Test 3 — OCR reranker (`test3_ocr_hybrid.py`)

Same blend, but stage 2 is Tesseract plus fuzzy matching of the decoded string
against candidate card names.

OCR quality:

| set | n | got text | exact match | ratio ≥ 0.8 | mean ratio |
|---|---|---|---|---|---|
| `eval_real` | 33 | 27 | 7 | 24 | 0.738 |
| `eval_video` | 19 | 8 | 0 | 0 | **0.070** |

Accuracy:

| set | a=1.0 | a=0.8 | a=0.6 | a=0.4 | a=0.0 |
|---|---|---|---|---|---|
| `eval_real` (any K, 3→200) | 97.0% | **100.0%** | 100.0% | 100.0% | 100.0% |
| `eval_video` (K=20) | 15.8% | 15.8% | 15.8% | 15.8% | 5.3% |

Conditioned on OCR success: baseline 80.0% → hybrid **82.9%**. Where OCR read
nothing, 41.2% either way — the reranker correctly does nothing rather than
guessing.

Two properties worth noting:

- **Robust to K and alpha.** `eval_real` holds 100% from K=3 to K=200 and from
  alpha=0.8 down to 0.0 (pure OCR). No delicate tuning.
- **OCR does not need to be accurate in absolute terms.** Only 7/33 decodes were
  exact, yet accuracy is 100%, because matching against a *restricted candidate
  list* is far easier than open-ended reading. "RAIGEKL, a" is unambiguous once
  the candidates are known.

Cost is **one OCR call per detection**, not per candidate — the candidate side is
plain string comparison. So this is O(1) extra work, roughly 50–150 ms.

With the Track-1 gate on top, over both eval sets: **32 shown, 32 correct, 100%
precision, 38.5% abstention.**

---

## The hybrid plan

```
YOLO detect
  └─ stage 1  whole-card DINOv2 + FAISS      -> top-K candidates (K=20)
       └─ stage 2  rectify card, OCR title strip,
                   fuzzy-match against the K candidate names
                   final = 0.8*whole_sim + 0.2*name_match
            └─ stage 3  gate: show only if sim>=0.70 AND margin>=0.027
                        else "hold steady / move closer"
```

Each stage earns its place for a different reason:

- **Stage 1** is the only thing that scales to 14,483 cards.
- **Stage 2** fixes the stable family confusions that stage 1 provably cannot —
  Kuriboh/Magikuriboh/Detonating Kuriboh, Monster Reborn/Monster Reborn Reborn,
  Dark Magician/…Magician of Black Magic. These are art-identical and
  name-distinct, so text is the right discriminator. Worth **+3pp to 100%** on
  `eval_real`.
- **Stage 3** converts the remaining failures into abstentions instead of
  confident wrong labels.

**Track 2 (cluster mining / hard negatives) is superseded for this purpose.** Its
target was exactly these family confusions, and OCR solves them outright at zero
training cost — no thousands of per-cluster heads, no fine-tuning that risks the
regression we already measured when ArcFace came in at 75.0% vs 76.9% base.
Hard-negative training remains the right tool only for confusions that are
name-identical too (alternate art of the same card), which our eval does not
contain.

## What this does not fix

`eval_video` stays at 15.8%. The recall@400 ceiling of 100% is real but
unreachable, because reaching it needs stage 2 to supply independent
information and on that footage there is none: strip Laplacian 3, OCR mean match
ratio 0.070, rectification failing on 11/19 crops. The pixels do not contain the
name.

That is an input-quality limit, not an architecture limit. It leaves Track 3
(narrow the candidate set) or better capture as the only routes for footage at
median frame Laplacian 13.

## Caveats

- `eval_real` is 33 crops over 10 cards; 100% is encouraging but small-sample.
  The claim it supports is "OCR resolves name-distinct families", not "the
  pipeline is 100% accurate".
- Correctness is measured against the labelled crop sets, not the whole video.
- Rectification is tuned on these two sets and will need hardening (it already
  falls through to `passthrough` on 13/52 crops overall).
