#!/usr/bin/env python3
"""
Registry of trained weights: savedModels/registry.jsonl, tracked in git.

The weights themselves stay out of git. Each line records one file in
savedModels/ by name and sha256, plus where it came from (training args,
epoch, code commit) and how it scored, so a checkpoint can always be traced
back and a silently replaced file is caught by `verify`.

  python model_registry.py add <src> <name> [--metric key=value ...] [--note "..."] [--file F]
  python model_registry.py list
  python model_registry.py verify
"""
import os
import sys
import json
import shutil
import hashlib
import argparse
import subprocess
from datetime import datetime, timezone

MODELS   = "./savedModels"
REGISTRY = os.path.join(MODELS, "registry.jsonl")
TRAIN_ARGS = ("task", "model", "data", "epochs", "imgsz", "batch", "lr0", "seed")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def entries():
    if not os.path.exists(REGISTRY):
        return []
    with open(REGISTRY) as f:
        return [json.loads(line) for line in f if line.strip()]


def git_commit():
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def ultralytics_meta(path):
    """Training provenance Ultralytics stores inside its checkpoints."""
    import torch
    ckpt = torch.load(path, weights_only=False, map_location="cpu")
    if not isinstance(ckpt, dict) or "train_args" not in ckpt:
        return {}
    args = ckpt["train_args"]
    # Saved epochs are 0-based; -1 marks a final, optimizer-stripped checkpoint.
    epoch = ckpt.get("epoch", -1)
    return {"trained": ckpt.get("date"),
            "epoch": epoch + 1 if epoch >= 0 else "final",
            "train_args": {k: args.get(k) for k in TRAIN_ARGS},
            "train_metrics": {k: round(v, 4) for k, v in (ckpt.get("train_metrics") or {}).items()
                              if k.startswith("metrics/")}}


def register(src, name, metrics=None, note="", source=None, file=None):
    """Copy src to savedModels/<name><ext> and record it. Returns the stored path.

    Names are write-once: re-registering the same file is a no-op, and a
    different file under an existing name is refused."""
    ext = os.path.splitext(src)[1]
    # `file` keeps an in-use path whose sidecars are keyed on it (e.g. <index>.calib.json).
    dst = os.path.join(MODELS, file or name + ext)
    digest = sha256(src)
    for e in entries():
        if e["name"] == name:
            if e["sha256"] != digest:
                sys.exit(f"{name} is already registered with different weights; pick a new name")
            return dst
    if os.path.abspath(src) != os.path.abspath(dst):
        if os.path.exists(dst) and sha256(dst) != digest:
            sys.exit(f"{dst} exists with different contents")
        shutil.copy2(src, dst)
    entry = {"name": name, "file": os.path.basename(dst), "sha256": digest,
             "bytes": os.path.getsize(dst), "source": source or os.path.abspath(src),
             "registered": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "code_commit": git_commit()}
    if ext == ".pt":
        entry.update(ultralytics_meta(dst))
    entry["metrics"] = metrics or {}
    entry["note"] = note
    with open(REGISTRY, "a") as f:
        f.write(json.dumps(entry) + "\n")
    return dst


def verify():
    bad = 0
    for e in entries():
        path = os.path.join(MODELS, e["file"])
        if not os.path.exists(path):
            print(f"MISSING  {e['name']}  ({e['file']})")
            bad += 1
        elif sha256(path) != e["sha256"]:
            print(f"CHANGED  {e['name']}  ({e['file']})")
            bad += 1
    print(f"{len(entries())} registered, {bad} problem(s)")
    return bad


def parse_metric(s):
    k, v = s.split("=", 1)
    try:
        return k, json.loads(v)
    except ValueError:
        return k, v


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("src")
    a.add_argument("name")
    a.add_argument("--metric", action="append", default=[], type=parse_metric, help="key=value")
    a.add_argument("--note", default="")
    a.add_argument("--file", help="Stored filename in savedModels/ (default <name><ext>)")
    sub.add_parser("list")
    sub.add_parser("verify")
    args = ap.parse_args()
    if args.cmd == "add":
        print(register(args.src, args.name, dict(args.metric), args.note, file=args.file))
    elif args.cmd == "list":
        for e in entries():
            print(f"{e['name']:32s} {e.get('trained') or '':20.16s} {json.dumps(e['metrics'])}  {e['note']}")
    else:
        sys.exit(1 if verify() else 0)
