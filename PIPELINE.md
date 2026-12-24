# The labelling pipeline — repo-wide runbook

**This is the established procedure for turning video into training data.** It is not one of several
options and it is not per-session. When new footage lands, run these stages in order; do not invent a
labelling scheme. `CLAUDE.md` carries the short form that every session loads; this file is the long
form with the exact scripts, flags, artifacts and guards.

Two batches have been through it end to end, and their artifacts are the reference implementation:

| batch | mined root | adjudication root | notes |
|---|---|---|---|
| dec22 | `~/data/yt_tournament/mined_dec22` | `mined_dec22/adj` | 198 videos, 100.9 h, 676,698 crops |
| Houston | `~/data/yt_tournament/houston` | `houston/tools_sweep` | 140,565 crops from `ycsHoustonD3` |
| dec23 (current) | `~/data/yt_tournament/mined_dec23` | `mined_dec23/adj` | driven by `pipeline_dec23.sh` |

Shared scripts live in `~/data/yt_tournament/discovery/scripts/`. Per-batch copies are made by `sed`
on the dec22 originals, because those scripts hardcode their batch paths.

---

## Stage 1 — Download

**Always delegated to a Sonnet subagent**, whatever the size (see *Downloads are delegated to Sonnet
subagents* in `CLAUDE.md` for why: it is the context re-read, not the token rate, that dominates).

- Output: `~/data/yt_tournament/downloads_<batch>/stageN/<video_id>.mp4`, plus `downloaded.archive`.
- Held-out ids: `downloads_dec22/HELDOUT_IDS.txt`.
- Claims ledger: `downloads_dec22/CLAIMS.tsv`, append-only, last row per `(video_id, job)` wins.
  Skip a video if another channel already claimed it for the same job, or if any row says `heldout`.
- Long jobs run under `caffeinate -i -m -s`; poll the log every 20-30 minutes, never per minute.

## Stage 2 — Mine card crops

Current promoted detector over every video at a fixed stride.

```sh
python3 mine_frames.py --video <file> --id=<video_id> --out <mined_root>/<id> \
    --detector <weights> --every 4
```

- Promoted detector: `round16hn`, weights at
  `~/data/detector_diag/r16_hardneg/runs/round16hn/weights/best.pt`. Check
  `~/data/detector_diag/TRAINING_LOG.md` first — the promoted round changes.
- Writes `crops.jsonl` (one row per crop, with `cls`) and the jpgs; `.done` / `.failed` on exit.
- `--min-size 48` drops crops whose short side is under 48 px.
- Driver: `mine_dec22.sh` mines three videos at a time and keeps picking up downloads as they finish,
  so stage 2 overlaps stage 1 instead of waiting for it.

> **Open discrepancy, do not paper over it.** `mine_frames.py` defaults to `--conf 0.3` and
> `mine_dec22.sh` never overrides it, so both completed batches were mined at **0.3** — while the
> repo's own mining rule says a detector used to mine or label runs at **`conf=0.001`**, reducing
> candidates by geometry/NMS/dedup rather than by a confidence cut. The rule and the implementation
> disagree. Raise it before the next batch rather than assuming either side; at 0.001 the crop count
> grows by roughly two orders of magnitude and the stage-3 cost grows with it, so this is a real
> decision about recall-vs-compute, not a typo to silently fix.

## Stage 3 — Recognise

Recogniser over every mined crop, ungated at inference, then gated for filing.

```sh
python3 tools/adjudication/predict_mined_frames.py <repo> <crops_dir> <predictions.jsonl> \
    --batch 64 --index savedModels/dino_index_b7.faiss \
    --meta savedModels/dino_meta_b7.json --ckpt savedModels/dino_lora_r6.pth
```

- Recogniser: r6 LoRA + b7 index. `--topk 200` gallery neighbours per crop.
- `predictions.jsonl` is **appended to, so a killed run resumes** — do not delete it to retry.
- Filing gate: `sim >= 0.40`, or `sim >= 0.25 and gap >= 0.80`.
- `build_recognized_<batch>.py` hardlinks gated predictions into `recognized/<predicted-card>/` and
  **excludes held-out video ids**, so no held-out pixel can reach training.

## Stage 4 — Triage into groups

`prep_adj_<batch>.py` groups crops by predicted card and splits them three ways:

| bucket | rule | what happens |
|---|---|---|
| **auto-accept** | `n >= 5` and `sim_med >= 0.60` and `sim_p10 >= 0.45` | straight to stage 8 |
| **review** | not auto-accept and `n >= 20` | judged in stage 5 |
| **parked** | everything else | held; too small to be worth judging |

Only the review groups cost judging time. Writes a Houston-style adj root at `<mined_root>/adj` with
`groups_index.json`.

## Stage 5 — Adjudicate each group

Claude reads one rendered sheet per group: 12 crops sampled across the group's similarity range, the
predicted card's official art, and the recogniser's own top-2..5 as hard negatives. One verdict per
group, recorded in `VERDICTS.md` and `adj/verdicts/block_*.json`:

| verdict | meaning | goes to |
|---|---|---|
| `confirmed` | the whole group is that card | stage 8 |
| `confirmed_partial` | the head is right, the tail has drifted | tail → stage 6 |
| `probable` | not sure | stage 6 |
| `unmatched` | provably a real card but **not** the predicted one | stage 7 |

**How to judge.** Earlier evidence beats later evidence, always:

1. **Frame type** — Spell/Trap (no pips), Xyz (rank pips, black), Link (edge arrows, no pips), Fusion
   (purple), Synchro (white), Ritual (blue), Effect (orange/tan), Normal (beige), Pendulum's lower
   ornamental divider. Frame type survives glare and blur better than anything else, and it is what
   broke every wrong prediction found so far. Wrong frame class is a mismatch however much the art
   seems to rhyme.
2. **Pip (level star) count** — decisive when countable. A card whose level differs from a countable
   pip row is excluded, full stop. Spells and Traps have no pips at all.
3. **Art composition and silhouette** — placement, facing, how much of the box the subject fills, and
   the background. Not colour.
4. **Palette last, and never alone.** Broadcast holo shifts cards cyan/magenta/gold and glare blows
   them to near-white. A shared palette is not evidence; a shared *structure* is.

**Most crops are rotated 180°.** The rectifier does not normalise rotation. The giveaway is the
rules-text box at the *top* and the title band at the *bottom*, with the attribute orb and pip row at
the bottom-left. Mentally rotate before comparing — never reject a candidate because its art "points
the wrong way". Crops are 110-220 px tall from 1080p, so fine text is usually gone. Some groups are
*mixed* (playmat, sleeve backs or hands among the cards): judge the dominant card and say so.

## Stage 6 — Relabel sweep (`probable` + `confirmed_partial` tails)

`relabel_sheets_<batch>.py` renders each group beside numbered candidate arts. Candidates are the
most frequent names across the group's crops' recogniser top-5 — a search over the whole gallery —
always including the original prediction. Three groups per sheet, width under 1568 px.

## Stage 7 — Gallery sweep (`unmatched`)

The full `cardDatabaseFull/` gallery — **14,697 cards** — split into **42 shards**, ~104 arts per
sheet, four sheets per shard.

- Every judge sees **all** queries and owns **one** shard, so the gallery is swept exactly once.
- **Nominating nothing is the correct answer for most queries**, since the true card is in exactly one
  of the 42 shards.
- **Judges return tile ids (`S07-042`), never names.** `shardNN.json` maps id to name. A hand-typed
  name can create a directory for a card that does not exist; an id cannot.
- Queries are rendered as `queries_N.png`, 5 per sheet, 6 randomly sampled crops each, labelled
  `[Qnn] currently filed as <wrong name> n=<group size>`.

## Stage 8 — Route, augment, train

`route_<batch>.py` writes verdicts plus auto-accept groups into `final_dataset_<batch>/<card>/` and
side lists.

- **Augmentation**: `broadcast_aug.py` renders an official scan the way a broadcast shows it —
  sleeved, slightly tilted, on a playmat, ~60-190 px tall, under coloured stage light, blurred and
  video-compressed. Backgrounds are real frames from the **training split only**; `eval/heldout_all.txt`
  videos are excluded, so no held-out pixel reaches training.
- **Training**: `finetune_arcface.py` (DINOv2-base + LoRA + ArcFace) or `train_rounds.py`.
- **Register the round in `~/data/detector_diag/rounds.json` before or at launch** (round, status,
  pid, start weights, data yaml, script, `live_log`, `results_csv`), then run `update_training_log.py`.
  While a round runs, re-run the updater every 5 minutes.
- **Before any finetune, render a few labelled frames and `open` them for the user to verify.**

An audit pass over already-`confirmed` groups (`adjudication/confirm_audit/`) measures how much
mislabelled data sits in the confirmed training set. Its standing instruction is **check the label, do
not agree with it** — at least one prior confirmation has already been proven wrong.

---

## Stages 9-11 — Reclaim the disk, then refill the queue

Full videos are scratch space, not corpus. Once a video's crops are extracted, the only things worth
keeping from it are the crops and a handful of short clips.

### Stage 9 — Cut evaluation clips *before* deleting anything

A deleted source cannot be re-cut without re-downloading, so clips come first and are verified
non-empty before stage 10 touches anything.

```sh
python3 -I scan_clips.py   --videos <id\tdur\tpath TSV> --model <detector> --out scan.jsonl
python3 -I select_clips.py --durations <id\tdur\tpath TSV> --predictions predictions.jsonl \
    --scan scan.jsonl --out-manifest clip_manifest.jsonl --out-dir <clips_dir> \
    --min-clips 2 --cap 5 --cap-long 5 --hard-slots 1 --skip-ids <csv> --cut
```

- Both scripts want a **3-column** `id<TAB>duration<TAB>abs_path` TSV.
- Layout: `<clips_dir>/<video_id>/clip_NN_tSSSSSS.mp4`, `SSSSSS` = start second in the source.
- Budget per video: `clamp(floor(0.30 * duration / 60), 2, 5)`.
- Selection uses two independent sources because each covers what the other lacks: `predictions.jsonl`
  (how many cards are on screen and *which cards they are*, so novelty is measured on card identity
  rather than a colour-histogram proxy) and the scan (brightness and blur — the conditions the
  detector measurably fails on, which the predictions file has no features for).
- Scoring per 60 s window: a **content gate** of ≥2 cards/frame (excludes commentary, standings and
  deck-profile segments), **density** z-scored within the video, **novelty** chosen greedily to
  maximise gate-passing card identities not already covered by earlier clips from the same video, and
  **separation** of ≥90 s between clip starts. The novelty term is what stops a budget of 5 becoming
  five views of the same board state.
- dec22 precedent: 899 clips from 193 in-scope videos, `~/data/yt_tournament/eval_clips_dec22/`.

### Stage 10 — Delete the full videos

Delete a video only once **both** hold: `crops.jsonl` and `.done` exist for it under the mined root,
**and** at least one clip for it is on disk.

- **Never delete an excluded id.** The exclusion set is the union of
  `~/data/detector_diag/detection_test_v1/QUARANTINE.tsv` (the frozen detector test set's source
  videos), `HELDOUT_IDS.txt`, and `wCeYJ_Vn-jw` — 30 ids as of dec23.
- Use **`trash`, never `rm -rf`**, and guard every path variable with `${VAR:?}`: an empty variable
  once made `trash` move the whole repo.
- Write the plan to a TSV (`id, DELETE|KEEP, reason, path`) and log every deletion, so what went is
  recoverable knowledge even after the files are gone.

> **This is where the pipeline is most dangerous.** 23 of the 24 frozen-test-set source videos were
> sitting in the dec23/dec23b download dirs. Run without the exclusion set, stage 2 would have mined
> them into training data — contaminating the only honest detector test set there is — and stage 10
> would then have deleted them, making tranche 2 uncuttable. Build the exclusion set before stage 2,
> not before stage 10.

### Stage 11 — Refill from the link records

With disk free, download the next batch from
`~/data/yt_tournament/discovery_dec23c/ALL_LINKS.tsv` — 5,433 de-duplicated URLs across three
discovery passes. Read that directory's `README.md` first.

**Read the `caution` column before piping anything to yt-dlp.** One row is
`DO_NOT_DOWNLOAD:already_ingested` (`uWOd7TkOu_A`, 11.72 h — already in the corpus as `ycsHoustonD3`)
and 62 are `verify_first` duplicate suspects. Safe extraction:

```sh
awk -F'\t' 'NR>1 && $7 !~ /DO_NOT_DOWNLOAD/ {print $2}' ALL_LINKS.tsv   # 5,432 URLs
```

49 rows carry `CAP_ARTIFACT`; that is **not** a download blocker — 11.92 h is YouTube's recording
ceiling, not a duplicate signature — but two of them are the EN and ZH posts of one KonamiAsia
stream, so take one, not both. Runtime duplicate flags are only meaningful at ≥2 h; below that,
collisions are coincidence (3 of 3 checked by hand).

Append a `CLAIMS.tsv` row per video before fetching. Then the loop returns to stage 1 — and the
download, as always, runs in a Sonnet subagent.

#### Automatic refill: `refill_watch.sh`

`refill_watch.sh` closes the loop without a human in it. **Deletion is the trigger, and it is a real
signal rather than a proxy**: stage 10 only trashes a video once its crops are extracted *and* its
clips are on disk, so `pipeline_dec23/DELETED` appearing means that footage has been fully harvested
and the disk it occupied is genuinely reclaimable. The watcher polls for that marker and exits 0
without fetching anything if the pipeline finishes having trashed nothing.

**Run `refill_watch_120.sh`.** It loops across harvest cycles rather than refilling once per launch:
when the cap is reached it waits for the directory to shrink, which only happens after the pipeline
has mined, clipped and trashed those sources. That wait *is* the recycling loop. Logs to
`downloads_refill/refill120.log`.

> The older `refill_watch.sh` in the same directory is a competing single-shot version from a parallel
> session. It enforces no total-size cap at all — only the disk floor and `MAX_HOURS` — and it re-sorts
> the order (see below), so prefer `refill_watch_120.sh`.

- **Round-robin across venues, best-first within them.** `refill_order.py` buckets eligible links by
  the venue or event named in the title (a ~150-token dictionary of cities, countries and series,
  longest-match first) and falls back to `ch:<channel>` when a title names no place — a different
  channel still means a different table, mat and lighting, which is the actual goal. It emits one pick
  per bucket per pass, so **consecutive downloads are always a different tournament or location**.
  Measured on the current records: 5,154 eligible rows across **604 groups** after filtering.
- **Ordered by training value, not at random.** Each candidate is scored from the columns
  `BACKLOG_CANDIDATES.tsv` actually measured, joined on `video_id` (4,773 of the 5,433 rows):
  `camera` (`webcam` +40, `table_cam` +30, `overhead_stream` 0 — the weakest measured domains first,
  and the saturated broadcast view last), `spotlight` (`no` +15, since an overlay panel means rendered
  card art, which the test set ignores and never scores), `corpus_channel: no` +20 (a channel the
  corpus does not hold means a new mat, table and lighting — the corpus spans only 40 channels, 36 of
  them one video), tier (B +12 > C +6 > A 0), non-English +8, a POV/shoulder-cam bonus +10 (the only
  rows that could plausibly move recognition: extreme angle, shallow depth of field), pre-2024 in the
  title +8 for older card frames, and duration penalties (−25 over 6 h, −12 over 4 h) because yield per
  hour collapses on full-day streams. Ties break randomly, so equals are sampled differently each run.
  **This deliberately inverts dec23c's own tiering**, which scored for coverage of discovery axes
  rather than for training value.
- **Do not re-sort the emitted order to hoist venue/event groups.** Locals and shop footage names no
  city, so every `table_cam`/`webcam` source sits in a `ch:` group; putting venue rows first buries the
  most useful material behind official overhead broadcast. A top-15 check returns POV and locals
  feature matches at 0.2–0.8 h each, which is what the cap should be spent on.
- **Two limits, both checked before every download.** `CAP_GB=120` — total bytes held in the refill
  directory at once — and `FLOOR_GB=60` free disk, the floor `dl_dec23b.sh` settled on because r18
  training, frame sampling and the frozen test set share this volume. `MAX_HOURS` (default 6) stops a
  single 11-hour stream swallowing a tenth of the cap for one domain.
- **Junk titles are filtered** before ranking: only the 260 dec23c rows went through that pass's
  content filter, so the 4,773 backlog rows are screened here for simulators (DuelingBook, EDOPro,
  Master Duel, Duel Links), Rush/Speed Duel, remote duels (including リモートデュエル), tutorials,
  unboxings (including 開封 / 개봉), set reviews, deck profiles and anime episodes — 216 rows dropped.
- The order is **rebuilt on each launch**, so anything downloaded, claimed or excluded since last time
  drops out automatically. `refill_order.py` is given the quarantine and held-out lists directly, so
  the 30 protected ids can never enter a refill; it also drops the one `DO_NOT_DOWNLOAD` row and holds
  back the 62 `verify_first` duplicate suspects unless `--include-verify-first` is passed.
- One `CLAIMS.tsv` row per video *before* it is fetched, then a second on success or failure, so a
  crashed run leaves evidence of what it had started.

---

## Driving the whole thing

`~/data/yt_tournament/discovery/scripts/pipeline_dec23.sh` is the worked example: it waits for the
download loops to exit, then chains stages 2 → 3 → 9 → 10 → 4 and stops at
`pipeline_dec23/READY_FOR_ADJUDICATION`, because stage 5 is a judging step that needs Claude in the
loop. It builds the exclusion set up front and applies it at both the mine and the delete step.
Copy and adapt it per batch; keep it under `caffeinate -i -m -s`.
