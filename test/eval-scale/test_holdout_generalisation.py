#!/usr/bin/env python3
"""
Does ArcFace/LoRA generalise to cards it never trained on?

This is the experiment the two earlier verdicts could not answer.  The first said
"no benefit" from a one-sample difference at n=52 (no power).  The second said
"+61pp" by degrading the very scans ArcFace trained on (memorisation: the same
comparison on real photos gave -3pp).

Here the queries are degraded scans of the cards WITHHELD from training, so the
model has never seen those pixels and has no ArcFace prototype for them.
Retrieval uses the embedding rather than the classifier head, so held-out cards
can still be ranked — which is exactly the one-shot question.

The index deliberately contains trained-on cards as distractors, matching
production (the real index holds everything) and being conservative for LoRA,
since sharper prototypes for trained cards make them stronger competitors.

Severity 3 is the operating point that matters: the base embedding sits at ~38%
there, so there is room to move in either direction.  Severities 0-1 are
saturated at 100% and severity 4 is near-hopeless for both.

Usage:
  python test_holdout_generalisation.py --lora savedModels/dino_lora_holdout.pth
  python test_holdout_generalisation.py --lora ... --n 2000 --distractors 6000
"""

import os
import sys
import json
import math
import random
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
os.chdir(REPO)

ap = argparse.ArgumentParser()
ap.add_argument("--lora",        required=True,
                help="Checkpoint trained with --holdout-frac; its held_out_names "
                     "field defines the evaluation set")
ap.add_argument("--n",           type=int, default=2000, help="held-out cards to query")
ap.add_argument("--distractors", type=int, default=6000, help="trained-on index cards")
ap.add_argument("--seed",        type=int, default=0)
ap.add_argument("--card-db",     default="cardDatabaseFull")
args = ap.parse_args()

OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

import cv2
import torch
import torch.nn.functional as F
import torchvision.transforms as TT
from PIL import Image
from yugioh_utils import DINOv2Extractor, _IMAGENET_MEAN, _IMAGENET_STD

ckpt = torch.load(args.lora, map_location="cpu", weights_only=False)
held = ckpt.get("held_out_names") or []
if not held:
    raise SystemExit(
        f"{args.lora} has no held_out_names — it was trained on every card, so "
        "generalisation cannot be measured with it. Retrain with --holdout-frac.")
print(f"checkpoint: epoch {ckpt.get('epoch')}, {ckpt.get('num_classes')} train classes, "
      f"{len(held)} held-out cards (frac={ckpt.get('holdout_frac')})")


def base_of(folder):
    p = folder.split("-")
    while p and p[-1].isdigit():
        p.pop()
    return "-".join(p).lower()


def first_img(folder):
    d = os.path.join(args.card_db, folder)
    for fn in sorted(os.listdir(d)):
        if fn.lower().endswith((".jpg", ".jpeg", ".png")):
            return os.path.join(d, fn)


folders = [f for f in os.listdir(args.card_db)
           if os.path.isdir(os.path.join(args.card_db, f))]
held_set = set(held)
trained = [f for f in folders if f not in held_set]

rng = random.Random(args.seed)
q_folders = rng.sample(held, min(args.n, len(held)))
d_folders = rng.sample(trained, min(args.distractors, len(trained)))

# Index = every queried held-out card + trained-on distractors
index_folders = q_folders + d_folders
index_paths = [(f, first_img(f)) for f in index_folders]
index_paths = [(f, p) for f, p in index_paths if p]
IDX_KEY = np.array([base_of(f) for f, _ in index_paths])
print(f"index: {len(index_paths)} cards "
      f"({len(q_folders)} held-out + {len(d_folders)} trained-on distractors)")

q_pairs = [(base_of(f), first_img(f)) for f in q_folders]
q_pairs = [(k, p) for k, p in q_pairs if p]
print(f"queries: {len(q_pairs)} held-out cards\n")


def corrupt(bgr, sev, r):
    """Same ladder as test_scaled_eval.py, calibrated to real capture stats."""
    if sev == 0:
        return bgr
    out = bgr
    sc = [1.0, 1.6, 2.4, 3.5, 5.0][sev]
    h, w = out.shape[:2]
    out = cv2.resize(out, (max(16, int(w / sc)), max(16, int(h / sc))),
                     interpolation=cv2.INTER_AREA)
    sig = [0, 0.6, 1.2, 2.0, 3.2][sev] * r.uniform(0.7, 1.3)
    if sig > 0.3:
        k = int(sig * 4) * 2 + 1
        out = cv2.GaussianBlur(out, (k, k), sig)
    ang = [0, 3, 7, 12, 18][sev] * r.uniform(-1, 1)
    if abs(ang) > 0.5:
        hh, ww = out.shape[:2]
        M = cv2.getRotationMatrix2D((ww / 2, hh / 2), ang, 1.0)
        out = cv2.warpAffine(out, M, (ww, hh), borderMode=cv2.BORDER_REPLICATE)
    q = [100, 80, 55, 35, 20][sev]
    if q < 100:
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    gl = [0, 0.10, 0.22, 0.35, 0.5][sev]
    if gl > 0:
        hh, ww = out.shape[:2]
        m = np.zeros((hh, ww), np.float32)
        cv2.ellipse(m, (int(ww * r.uniform(.3, .7)), int(hh * r.uniform(.2, .5))),
                    (ww // 3, hh // 4), r.randint(0, 180), 0, 360, 1.0, -1)
        m = cv2.GaussianBlur(m, (0, 0), max(hh, ww) / 10.0) * gl
        out = np.clip(out.astype(np.float32) + m[:, :, None] * 255, 0, 255).astype(np.uint8)
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


tf = TT.Compose([TT.Resize((224, 224)), TT.ToTensor(),
                 TT.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD)])
SEVERITIES = [0, 1, 2, 3, 4]

print("loading images...", flush=True)
idx_imgs = [cv2.imread(p) for _, p in index_paths]
q_imgs = [cv2.imread(p) for _, p in q_pairs]
keep = [i for i, im in enumerate(q_imgs) if im is not None]
q_imgs = [q_imgs[i] for i in keep]
q_keys = [q_pairs[i][0] for i in keep]
print(f"done ({len(q_imgs)} queries usable)\n")


def run(tag, lora):
    ex = DINOv2Extractor(lora_checkpoint=lora)
    model, device = ex.model, ex.device

    @torch.no_grad()
    def embed(bgrs, bs=48):
        outs = []
        for i in range(0, len(bgrs), bs):
            pils = [Image.fromarray(cv2.cvtColor(b, cv2.COLOR_BGR2RGB))
                    for b in bgrs[i:i + bs]]
            t = torch.cat([tf(p).unsqueeze(0) for p in pils]).to(device)
            h = model(pixel_values=t).last_hidden_state
            v = F.normalize(h[:, 0, :], dim=1) + F.normalize(h[:, 1:, :].mean(1), dim=1)
            outs.append(F.normalize(v, p=2, dim=1).cpu().numpy())
        return np.concatenate(outs, 0)

    print(f"[{tag}] embedding index ({len(idx_imgs)})...", flush=True)
    DB = embed(idx_imgs)
    res = {}
    for sev in SEVERITIES:
        r = random.Random(args.seed * 100 + sev)
        Q = embed([corrupt(im, sev, r) for im in q_imgs])
        t1 = t5 = 0
        for i, key in enumerate(q_keys):
            sims = DB @ Q[i]
            top = np.argpartition(-sims, 5)[:5]
            top = top[np.argsort(-sims[top])]
            names = IDX_KEY[top]
            t1 += names[0] == key
            t5 += key in set(names.tolist())
        n = len(q_keys)
        lo, hi = wilson(t1, n)
        res[sev] = {"n": n, "top1": int(t1), "top5": int(t5),
                    "top1_pct": 100 * t1 / n, "top5_pct": 100 * t5 / n,
                    "ci": [lo, hi]}
        print(f"[{tag}] sev {sev}: top1 {100*t1/n:>5.1f}% [{lo:.1f},{hi:.1f}]  "
              f"top5 {100*t5/n:>5.1f}%", flush=True)
    del ex
    return res


arms = {"base": run("base", None), "lora": run("lora", args.lora)}

print("\n=== HELD-OUT CARDS: does the fine-tune generalise? ===")
print(f"{'sev':>4} {'n':>5} {'base top1':>20} {'lora top1':>20} {'delta':>9} {'sig?':>6}")
print("-" * 68)
for sev in SEVERITIES:
    b, l = arms["base"][sev], arms["lora"][sev]
    sig = "yes" if (l["ci"][0] > b["ci"][1] or b["ci"][0] > l["ci"][1]) else "no"
    print(f"{sev:>4} {b['n']:>5} {b['top1_pct']:>8.1f}% [{b['ci'][0]:>4.1f},{b['ci'][1]:>4.1f}]"
          f" {l['top1_pct']:>8.1f}% [{l['ci'][0]:>4.1f},{l['ci'][1]:>4.1f}]"
          f" {l['top1_pct']-b['top1_pct']:>+8.1f}pp {sig:>6}")

json.dump({"config": vars(args), "held_out": len(held), "arms": arms},
          open(os.path.join(OUT, "holdout_generalisation.json"), "w"), indent=2)

s3b, s3l = arms["base"][3], arms["lora"][3]
print(f"\nOperating point (severity 3): base {s3b['top1_pct']:.1f}% -> "
      f"lora {s3l['top1_pct']:.1f}%  ({s3l['top1_pct']-s3b['top1_pct']:+.1f}pp)")
print("These are cards the fine-tune never saw, so this is generalisation, not")
print("memorisation. Compare with the contaminated +61.4pp on trained-on scans.")
print(f"\nwrote {os.path.join(OUT, 'holdout_generalisation.json')}")
