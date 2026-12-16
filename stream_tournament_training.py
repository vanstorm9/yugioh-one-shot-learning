#!/usr/bin/env python3
"""
Train on tournament footage without keeping it: download a batch, mine crops, delete the footage.

Each round takes --batch-size unprocessed spotlight videos from the discovery queue and runs them
through build_youtube_dataset.py (which already deletes each download once it is cut to clips),
mines labelled card crops out of those clips with mine_broadcast_crops.py, then deletes the clips.
Only the crops survive. They are ~10x smaller than the clips they came from, which is what makes
the whole queue fit on this disk.

Pseudo-labelling and training run every --train-every rounds over the WHOLE accumulated mine, not
over the newest batch alone: one pass on only the latest crops would pull the embedder toward them
and lose what the earlier batches taught it. Re-labelling the whole mine is also how a better
checkpoint earns extra training data, since the label filter is the recognizer's own top-1.

Clips of held-out videos are never deleted -- eval_broadcast_events.py still needs them.

  python stream_tournament_training.py --rounds 4 --batch-size 5 --train-every 2
  python stream_tournament_training.py --rounds 1 --dry-run
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=os.path.expanduser("~/data/yt_tournament"))
ap.add_argument("--rounds", type=int, default=1, help="batches to process this run")
ap.add_argument("--batch-size", type=int, default=5, help="videos downloaded per round")
ap.add_argument("--train-every", type=int, default=2,
                help="pseudo-label and train every N rounds (0 = mine only, never train)")
ap.add_argument("--priority", type=int, default=1,
                help="queue priority to pull; 1 is the spotlight-overlay subset that yields labels")
ap.add_argument("--ckpt", default="savedModels/dino_lora_broadcast.pth",
                help="checkpoint to label with and fine-tune from; rewritten after each training run")
ap.add_argument("--detector", default="savedModels/detector_obb_round2.pt")
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--min-free-gb", type=float, default=40.0)
ap.add_argument("--keep-clips", action="store_true", help="don't delete clips after mining")
ap.add_argument("--dry-run", action="store_true", help="print the commands and the batch, run nothing")
a = ap.parse_args()

MINED = os.path.join(a.root, "mined")


def free_gb():
    s = os.statvfs(a.root)
    return s.f_bavail * s.f_frsize / 1024 ** 3


def run(cmd):
    print("+", " ".join(cmd), flush=True)
    if not a.dry_run:
        subprocess.run(cmd, check=True)


def processed_ids():
    """Ids not worth trying again: the last attempt neither errored nor was interrupted.

    A download that failed on an expired cookie or a yt-dlp bug still writes a row, so keying
    on presence alone would retire a video for a reason that has nothing to do with the video.
    """
    p = os.path.join(a.root, "processed.jsonl")
    if not os.path.exists(p):
        return set()
    last = {}
    for line in open(p):
        if line.strip():
            r = json.loads(line)
            last[r["id"]] = r.get("status", "")
    return {vid for vid, st in last.items() if not st.startswith("error")}


def mined_ids():
    p = os.path.join(MINED, "crops.jsonl")
    if not os.path.exists(p):
        return set()
    return {json.loads(line)["id"] for line in open(p) if line.strip()}


def next_batch(done):
    """The next --batch-size queued videos at --priority that have not been processed."""
    out = []
    with open(os.path.join(a.root, "discovery", "queue.jsonl")) as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("priority") == a.priority and r["id"] not in done:
                out.append(r["id"])
                if len(out) == a.batch_size:
                    break
    return out


held = set(open(os.path.join(a.root, "eval", "heldout_all.txt")).read().split())
ytdlp = shutil.which("yt-dlp") or "yt-dlp"

for rnd in range(1, a.rounds + 1):
    if free_gb() < a.min_free_gb:
        sys.exit(f"STOP: {free_gb():.0f} GB free, under the {a.min_free_gb:.0f} GB floor")

    batch = next_batch(processed_ids())
    if not batch:
        print(f"queue exhausted at priority {a.priority}")
        break
    print(f"\n=== round {rnd}/{a.rounds}  {len(batch)} videos  {free_gb():.0f} GB free ===", flush=True)
    print("  " + " ".join(batch), flush=True)

    # Ids can start with "-", which --ids cannot take.
    ids_file = os.path.join(a.root, "tmp", "stream_batch.txt")
    os.makedirs(os.path.dirname(ids_file), exist_ok=True)
    if not a.dry_run:
        with open(ids_file, "w") as fh:
            fh.write("\n".join(batch) + "\n")
    run([sys.executable, "build_youtube_dataset.py", "--ids-file", ids_file,
         "--root", a.root, "--ytdlp", ytdlp, "--min-free-gb", str(a.min_free_gb),
         "--retry-status", "error"])
    run([sys.executable, "mine_broadcast_crops.py", "--root", a.root,
         "--out", MINED, "--detector", a.detector])

    if not a.keep_clips:
        for vid in set(mined_ids() if not a.dry_run else batch) & set(batch) - held:
            for f in glob.glob(os.path.join(a.root, "clips", vid, "*.mp4")):
                print("  rm", os.path.relpath(f, a.root), flush=True)
                if not a.dry_run:
                    os.remove(f)

    if a.train_every and rnd % a.train_every == 0:
        run([sys.executable, "pseudo_label_mined.py", "--ckpt", a.ckpt, "--mined", MINED])
        run([sys.executable, "finetune_arcface.py", "--extra-jsonl", os.path.join(MINED, "pseudo.jsonl"),
             "--init", a.ckpt, "--save-path", a.ckpt, "--epochs", str(a.epochs)])

print(f"\ndone. {free_gb():.0f} GB free, {len(glob.glob(os.path.join(MINED, '*.jpg')))} crops mined")
