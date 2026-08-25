# Input resolution: is 224×224 too small?

**Question.** Every crop is resized to 224×224 before DINOv2 sees it, which
squeezes an 813×1185 scan's ~602×83 title strip to roughly 170×15 and flattens
fine art detail. DINOv2 is a ViT with patch size 14 that interpolates its
position embeddings, and its own `config.image_size` is **518** — so 224 runs the
model well below its native resolution. Would 448 be better?

**Answer: no. Higher resolution is measurably worse, and costs 5× more.**

```bash
python3 test_resolution_sweep.py
```

Both sides must match — a query embedded at 448 cannot be compared against an
index built at 224 — so this uses a mini-index (14 eval ground-truth cards +
2000 distractors) embedded at the same resolution as the queries. The 224 row
reproduces the full-index measurement exactly (`eval_video` 36.8%), which is the
control that says the proxy is sound.

## Results

| res | patches | overall top-1 | `eval_real` | `eval_video` | true sim | margin | ms/img |
|---|---|---|---|---|---|---|---|
| **224** | 256 | **76.9%** | **100.0%** | **36.8%** | 0.778 | +0.065 | **7.3** |
| 336 | 576 | 69.2% | 97.0% | 21.1% | 0.774 | +0.060 | 17.7 |
| 448 | 1024 | 67.3% | 97.0% | 15.8% | 0.781 | +0.061 | 36.9 |

## Why more pixels hurt

**224 downsampling is accidentally doing domain alignment.** The database side is
a sharp 813×1185 scan; the query side is a 473×618 blurry video crop. Squashing
both to 224 is an aggressive low-pass filter that discards detail the *query
never had*, so the two embeddings end up describing comparable amounts of
information.

Raise the resolution and that stops being true: the database scan keeps fine
detail the blurry crop cannot supply, so the pair diverges. Higher resolution
does not add information to a blurry query — it just makes the blur explicit, and
**amplifies the domain gap**.

The per-set split is exactly what that predicts. Sharp crops
(`eval_real`, 707×1006) barely move: 100% → 97%. Blurry crops
(`eval_video`, 473×618) collapse: 36.8% → 15.8%. The degradation tracks how far
each set is from the database's sharpness, not the resolution itself.

## Why this does not contradict the OCR result

Reading the title with OCR *does* help (`eval_real` 97% → 100%), and that is
consistent: OCR reads the rectified title strip at **native crop resolution** on
a separate path, and never passes through the 224 bottleneck at all.

So the two findings compose rather than conflict:

- **low resolution for global retrieval** — robust, domain-aligning, cheap
- **full resolution on a narrow region for text** — where new information
  genuinely enters

Feeding the whole card at high resolution gets the worst of both: it pays the
quadratic attention cost, keeps asking a texture summariser to judge glyphs, and
widens the sharp-vs-blurry gap.

## If you did want to go high-res

The untested variant that might work is **resolution-matched indexing**: blur and
downsample the database side to match the query's measured sharpness before
embedding, so both sides carry the same information content. That attacks the
divergence directly rather than hoping more pixels help. It costs a full index
rebuild per target resolution, so it needs a stronger prior than we have to
justify.

## Caveats

- Mini-index of 2032 cards; ranks scale roughly ×7 for the full 14,483.
- 52 crops over 14 cards. The claim supported is directional ("more pixels do not
  help here"), not a precise effect size.
- Timings are MPS on this machine, batch-size-adjusted per resolution to fit
  memory, so they indicate scaling rather than absolute throughput.
