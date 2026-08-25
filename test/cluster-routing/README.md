# Cluster routing + per-cluster mini-classifier

**Question.** Use DINOv2 to route a card to a cluster of similar cards, then a
small specialist classifier picks the winner within that cluster. Does it work?

**Answer: no, and the reason is a hard trade-off rather than an implementation
detail.** The design needs clusters that are simultaneously (a) small enough for a
"mini"-classifier to be mini and (b) large enough to contain the truth. On this
data those two requirements do not overlap.

```bash
python3 test_cluster_routing.py
```

## The measurement that decides it

Clusters are connected components of the "cosine ≥ threshold" graph over one clean
vector per card (14,483 cards). Single-linkage is deliberately the *generous*
reading — it produces the largest clusters, so it gives the design the best
possible routing accuracy.

Routing accuracy = is the true card in the same cluster as stage-1's top-1? That
is the **ceiling** for any per-cluster specialist: route wrong and the specialist
can only confidently pick the best member of the wrong cluster.

| threshold | largest cluster | cards in a cluster | models needed | `eval_real` routing | `eval_video` routing |
|---|---|---|---|---|---|
| 0.86 | **9280** | 66.9% | 164 | 100.0% | 68.4% |
| 0.88 | **7223** | 52.8% | 183 | 97.0% | 68.4% |
| 0.90 | **4696** | 35.5% | 184 | 97.0% | 57.9% |
| 0.92 | 1743 | 15.3% | 198 | 97.0% | **15.8%** |
| 0.94 | 18 | 2.4% | 137 | 97.0% | **15.8%** |

Stage-1 top-1 for reference: `eval_real` **97.0%**, `eval_video` **15.8%**.

Read the last two columns against that reference:

- **`eval_video` routing only beats stage-1 at thresholds where the largest
  cluster holds 4,696–9,280 cards.** A 9,280-way "mini"-classifier over a
  14,483-card database is not a specialist, it is the original problem with extra
  routing latency. And single-linkage is why: at loose thresholds everything
  chains into one blob.
- **At 0.92 and above, where clusters are genuinely small (≤18 cards at 0.94),
  routing accuracy collapses to exactly stage-1's 15.8%** — the cluster contains
  the top-1 and nothing else useful, so it adds no information.
- **On `eval_real` routing never exceeds 97.0–100%**, i.e. it tracks stage-1
  accuracy. Headroom is 0–3pp: one crop.

There is no threshold where clusters are small *and* routing is better than what
stage 1 already gives.

## Why the observed confusions are not clusterable

At threshold 0.90, roughly half the real errors do fall in the same cluster:

| truth | stage-1 top-1 | same cluster? |
|---|---|---|
| stardust-dragon | vagnawa-the-mooneating-dragon | no |
| stardust-dragon | lightstorm-dragon | no |
| stardust-dragon | goldd-wulord-of-dark-world | YES |
| stardust-dragon | hamon-lord-of-striking-thunder | YES |
| arcana-knight-joker | odin-father-of-the-aesir | no |
| arcana-knight-joker | mekkknight-spectrum-supreme | YES |
| ydragon-head | vallon-the-super-psy-skyblaster | YES |

But the "YES" rows are only YES because that cluster holds 4,696 cards. These are
the arbitrary collapsed-neighbourhood confusions documented in
`test/confusion-analysis/` — Stardust Dragon is a white-bordered Synchro and
Goldd/Hamon are orange-bordered Effect monsters. They share a component through
chaining, not resemblance. Clustering has not identified a meaningful family; it
has identified that blurry embeddings are all near each other.

## What the design was actually for, and why it is moot

Its real target was the *stable* family confusions — Kuriboh / Magikuriboh /
Detonating Kuriboh, Monster Reborn / Monster Reborn Reborn, Dark Magician /
…Magician of Black Magic. Those are genuine tight clusters and disambiguation
there is well posed.

That problem is already solved. Reading the card name with OCR takes `eval_real`
from 97.0% to **100.0%** (see `test/hybrid-title-rerank/`) at zero training cost,
because those cards are art-identical and *name-distinct* — text is the natural
discriminator. A per-cluster classifier would attack the same cases with:

- ~184 models to train, version and serve
- one training image per class, so it must learn a boundary from augmentation
  alone that the backbone does not already encode
- the same 224×224 pixels DINOv2 already saw, so no new information — and we
  separately measured that a fine-tuned head does not beat the frozen backbone
  (ArcFace/LoRA: 75.0% vs 76.9%)

## The part of the idea worth keeping

Cluster structure is still useful as an **abstention label** rather than a
classifier: route to a cluster, fail to resolve within it, and report
"Kuriboh family — undetermined" instead of guessing a member. That composes with
the Track-1 gate already shipped.

The cluster statistics also usefully size the confusable population: at 0.90,
**35.5% of cards** share a component with another card, and DB-wide the median
nearest different card sits at 0.885 while a correct match on a good photo scores
~0.920 — a ~0.035 margin. That is the number any future discriminative training
has to widen.

## Caveats

- Single-linkage chains aggressively; average-linkage or k-NN-capped clusters
  would give smaller maxima but strictly *lower* routing accuracy, so the
  conclusion only gets stronger.
- 52 eval crops over 14 cards; `eval_video` is 19 crops dominated by one blurry
  pan. The claim supported is about the routing/size trade-off, which is measured
  on all 14,483 cards, not about precise accuracy figures.
