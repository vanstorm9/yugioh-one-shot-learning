#!/usr/bin/env python3
"""
One self-training round for the OBB card detector over the streamed data.

Fine-tunes the current teacher on synthetic data (replayed so it is not
forgotten) plus every real frame streamed so far, scores every epoch on
detection_val + reviewed streamed val, keeps the best,
and promotes it to teacher only if real-val AP50 improves. A promoted teacher
re-labels the streamed train frames (stream_detector_data.py relabel).

  python train_rounds.py --teacher <best.pt> [--epochs 10]
"""
import os
import sys
import glob
import json
import random
import argparse
import subprocess

from model_registry import register

STREAM   = "./detection_stream"
SYNTH    = "./detection_dataset_v3"
ROUNDS   = os.path.join(STREAM, "rounds.json")

ap = argparse.ArgumentParser()
ap.add_argument("--teacher", required=True)
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--synth", type=int, default=3000, help="Synthetic images replayed per round")
ap.add_argument("--imgsz", type=int, default=1024)
# optimizer=auto picks AdamW at lr 0.001667 for these runs and ignores --lr0.
ap.add_argument("--optimizer", default="auto")
ap.add_argument("--lr0", type=float, default=0.002)
# Adding a class reinitialises the head's classification branch (the DFL/box branch is
# nc-independent and still transfers), so expect AP50 to dip for an epoch or two.
ap.add_argument("--names", default="card,card_back",
                help="Comma-separated class names; sets nc in the round yaml.")
ap.add_argument("--bg", default="", nargs="?",
                help="Extra directory of background (empty-label) images to mix in.")
ap.add_argument("--real-roots", default="train,cam_train,mat_train,sleeve_train",
                help="detection_stream subdirs holding the real train frames, so relabelled "
                     "copies can be swapped in for the pseudo-labelled originals.")
# Promotion otherwise re-pseudo-labels train/ from the new model, which discards any
# curated labels and is what let false positives accumulate over rounds.
ap.add_argument("--no-relabel", action="store_true",
                help="Do not re-pseudo-label train/ after a promotion.")
# Rounds 1-9 validated and promoted against pseudo-labelled val roots, which label 257
# cards where a hand-adjudicated pass finds 504 - so the metric deciding promotion was
# itself contaminated. Point this at a reviewed val set to measure honestly.
ap.add_argument("--val-roots", default="./detection_val," + os.path.join(STREAM, "val"),
                help="Comma-separated roots holding the val frames used both for "
                     "in-training validation and for the promotion decision.")
# Round 10 lost epoch0-7 to an external cleanup of detection_stream/runs mid-run and could
# only score 2 of its 10 checkpoints; round 9's best epoch was epoch1, so that sample matters.
ap.add_argument("--project", default=os.path.join(STREAM, "runs"),
                help="Where Ultralytics writes per-epoch checkpoints.")
args = ap.parse_args()
CLASS_NAMES = [n.strip() for n in args.names.split(",") if n.strip()]
VAL_ROOTS = [r.strip() for r in args.val_roots.split(",") if r.strip()]


def labelled(root):
    """Images under root/images that have a label file (reviewed or pseudo)."""
    out = []
    for p in sorted(glob.glob(os.path.join(root, "images", "*.jpg"))):
        if os.path.exists(os.path.join(root, "labels", os.path.basename(p)[:-4] + ".txt")):
            out.append(os.path.abspath(p))
    return out


def write_list(name, paths):
    path = os.path.abspath(os.path.join(STREAM, f"{name}.txt"))
    with open(path, "w") as f:
        f.write("\n".join(paths) + "\n")
    return path


def real_val_ap(model_path):
    out = subprocess.run([sys.executable, "eval_detector.py", "--model", model_path,
                          "--imgsz", str(args.imgsz), "--data", *VAL_ROOTS],
                         capture_output=True, text=True).stdout
    print(out, flush=True)
    for line in out.splitlines():
        if line.strip().startswith("all"):
            return float(line.split("AP50")[1].split()[0]), int(line.split("n=")[1].split()[0])
    return 0.0, 0


rounds = json.load(open(ROUNDS)) if os.path.exists(ROUNDS) else []
n = len(rounds) + 1
random.seed(n)
synth = sorted(glob.glob(os.path.abspath(os.path.join(SYNTH, "images", "train", "*.jpg"))))
synth = random.sample(synth, min(args.synth, len(synth)))
real = [p for r in args.real_roots.split(",") if r.strip()
        for p in labelled(os.path.join(STREAM, r.strip()))]
if args.bg:
    bg = labelled(args.bg)
    print(f"  + {len(bg)} background images from {args.bg}", flush=True)
    real += bg
val = [p for root in VAL_ROOTS for p in labelled(root)]
print(f"round {n}: {len(synth)} synthetic + {len(real)} real train, {len(val)} real val", flush=True)

yaml_path = os.path.join(STREAM, f"round{n}.yaml")
with open(yaml_path, "w") as f:
    f.write(f"train: {write_list(f'round{n}_train', synth + real)}\n")
    f.write(f"val: {write_list(f'round{n}_val', val)}\n")
    f.write(f"nc: {len(CLASS_NAMES)}\nnames: {CLASS_NAMES!r}\n")

baseline, _ = real_val_ap(args.teacher)

import torch
from ultralytics import YOLO
from ultralytics.utils import tal


def get_box_metrics(self, pd_scores, pd_bboxes, gt_labels, gt_bboxes, mask_gt):
    """tal.TaskAlignedAssigner.get_box_metrics with the mask indices computed on CPU.

    On MPS, nonzero() over the (bs, n_boxes, anchors) mask returns corrupt
    indices once frames hold many cards ("shape mismatch" / "index out of
    bounds" crashes); integer indexing with CPU-computed indices is stable."""
    na = pd_bboxes.shape[-2]
    b, g, a = (i.to(pd_scores.device) for i in mask_gt.bool().cpu().nonzero(as_tuple=True))
    overlaps = torch.zeros([self.bs, self.n_max_boxes, na], dtype=pd_bboxes.dtype, device=pd_bboxes.device)
    bbox_scores = torch.zeros([self.bs, self.n_max_boxes, na], dtype=pd_scores.dtype, device=pd_scores.device)
    bbox_scores[b, g, a] = pd_scores[b, a, gt_labels.squeeze(-1).long()[b, g]]
    overlaps[b, g, a] = self.iou_calculation(gt_bboxes[b, g], pd_bboxes[b, a])
    return bbox_scores.pow(self.alpha) * overlaps.pow(self.beta), overlaps


tal.TaskAlignedAssigner.get_box_metrics = get_box_metrics

model = YOLO(args.teacher)
res = model.train(data=yaml_path, epochs=args.epochs, imgsz=args.imgsz, batch=16, device="mps",
                  workers=8, optimizer=args.optimizer, lr0=args.lr0, warmup_epochs=1, close_mosaic=3,
                  project=os.path.abspath(args.project), name=f"round{n}",
                  exist_ok=True, plots=False, save_period=1)

# Ultralytics' best.pt is chosen by class-aware mAP50-95 on the few reviewed frames
# in round val; pick the epoch by the same real-val AP50 that decides promotion.
wdir = os.path.join(str(res.save_dir), "weights")
epoch_ckpts = sorted(glob.glob(os.path.join(wdir, "epoch*.pt")),
                     key=lambda p: int(os.path.basename(p)[5:-3]))
epoch_ap = {}
for ckpt in epoch_ckpts:
    epoch_ap[ckpt] = real_val_ap(ckpt)
    print(f"  {os.path.basename(ckpt)}: real-val AP50 {epoch_ap[ckpt][0]:.1f}", flush=True)
best = max(epoch_ap, key=lambda p: epoch_ap[p][0])
ap50, n_boxes = epoch_ap[best]
promoted = ap50 > baseline
best = register(best, f"detector_obb_round{n}",
                {"real_ap50": ap50, "real_val_boxes": n_boxes, "eval_imgsz": args.imgsz,
                 "teacher_ap50": baseline, "promoted": promoted},
                note=f"self-training round {n} from {os.path.basename(args.teacher)}, "
                     f"optimizer {args.optimizer} lr0 {args.lr0}")
for ckpt in epoch_ckpts:
    os.remove(ckpt)     # the chosen one is now in savedModels/
rounds.append({"round": n, "teacher": args.teacher, "model": best, "synthetic": len(synth),
               "real_train": len(real), "real_val": len(val),
               "epoch_ap50": {os.path.basename(k)[:-3]: v[0] for k, v in epoch_ap.items()},
               "teacher_ap50": baseline, "ap50": ap50, "promoted": promoted})
json.dump(rounds, open(ROUNDS, "w"), indent=1)
print(f"round {n}: real-val AP50 {baseline:.1f} -> {ap50:.1f}  "
      f"{'PROMOTED' if promoted else 'kept old teacher'}", flush=True)
if promoted and not args.no_relabel:
    subprocess.run([sys.executable, "stream_detector_data.py", "relabel", "--teacher", best], check=True)
elif promoted:
    print("  skipping relabel: --no-relabel", flush=True)
