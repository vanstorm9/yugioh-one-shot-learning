#!/usr/bin/env python3
"""
A/B two embeddings with enough samples to actually conclude something.

Why this exists: the ArcFace/LoRA verdict was based on 40/52 vs 39/52 — a ONE
sample difference, 95% CIs [63.9, 86.3] vs [61.8, 84.8].  That is not evidence
either way.  Detecting a 5pp change at ~80% power needs roughly 1100 samples per
arm, and the labelled crop sets give 52.

So this builds a large evaluation on the fly: sample N cards from the whole
database, degrade each one with a calibrated corruption, and retrieve against an
index built with the SAME model.  No images are written to disk.

Calibration: real captures measured Laplacian variance ~1322 (eval_real, works)
down to ~83 (eval_video, fails), so the corruption ladder spans that range and
the result is reported per severity band.  A single aggregate number would hide
where an embedding actually differs.

Honest limits: synthetic degradation is not the real domain gap, so absolute
numbers here are optimistic — the true card is always a clean row in the index.
It is a valid instrument for COMPARING two embeddings under identical treatment,
which is exactly the question "does training help".

Usage:
  python test_scaled_eval.py                       # base only
  python test_scaled_eval.py --lora savedModels/dino_lora_arcface.pth
  python test_scaled_eval.py --n 2000 --distractors 6000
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
ap.add_argument("--n",           type=int, default=1200, help="queries per arm")
ap.add_argument("--distractors", type=int, default=5000, help="extra index cards")
ap.add_argument("--lora",        default=None, help="LoRA checkpoint for arm B")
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


def base_of(folder):
    p = folder.split("-")
    while p and p[-1].isdigit():
        p.pop()
    return "-".join(p).lower()


folders = [f for f in os.listdir(args.card_db)
           if os.path.isdir(os.path.join(args.card_db, f))]
by_base = {}
for f in folders:
    by_base.setdefault(base_of(f), []).append(f)


def first_img(folder):
    d = os.path.join(args.card_db, folder)
    for fn in sorted(os.listdir(d)):
        if fn.lower().endswith((".jpg", ".jpeg", ".png")):
            return os.path.join(d, fn)


rng = random.Random(args.seed)
all_bases = sorted(by_base)
query_bases = rng.sample(all_bases, min(args.n, len(all_bases)))
rest = [b for b in all_bases if b not in set(query_bases)]
index_bases = query_bases + rng.sample(rest, min(args.distractors, len(rest)))

index_paths = [(b, first_img(by_base[b][0])) for b in index_bases]
index_paths = [(b, p) for b, p in index_paths if p]
IDX_BASE = np.array([b for b, _ in index_paths])
print(f"index: {len(index_paths)} cards   queries: {len(query_bases)}")


# ---------------------------------------------------------------------------
# Corruption ladder, calibrated to the measured real-capture range
# ---------------------------------------------------------------------------
def corrupt(bgr, severity, r):
    """severity 0 = clean, 4 = worse than the failing video crops."""
    if severity == 0:
        return bgr
    out = bgr
    # shrink first: real crops are 470-710px wide, scans are 813
    scale = [1.0, 1.6, 2.4, 3.5, 5.0][severity]
    h, w = out.shape[:2]
    out = cv2.resize(out, (max(16, int(w / scale)), max(16, int(h / scale))),
                     interpolation=cv2.INTER_AREA)
    sig = [0, 0.6, 1.2, 2.0, 3.2][severity] * r.uniform(0.7, 1.3)
    if sig > 0.3:
        k = int(sig * 4) * 2 + 1
        out = cv2.GaussianBlur(out, (k, k), sig)
    ang = [0, 3, 7, 12, 18][severity] * r.uniform(-1, 1)
    if abs(ang) > 0.5:
        hh, ww = out.shape[:2]
        M = cv2.getRotationMatrix2D((ww / 2, hh / 2), ang, 1.0)
        out = cv2.warpAffine(out, M, (ww, hh), borderMode=cv2.BORDER_REPLICATE)
    q = [100, 80, 55, 35, 20][severity]
    if q < 100:
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    gl = [0, 0.10, 0.22, 0.35, 0.5][severity]
    if gl > 0:
        hh, ww = out.shape[:2]
        m = np.zeros((hh, ww), np.float32)
        cv2.ellipse(m, (int(ww * r.uniform(.3, .7)), int(hh * r.uniform(.2, .5))),
                    (ww // 3, hh // 4), r.randint(0, 180), 0, 360, 1.0, -1)
        m = cv2.GaussianBlur(m, (0, 0), max(hh, ww) / 10.0) * gl
        out = np.clip(out.astype(np.float32) + m[:, :, None] * 255, 0, 255).astype(np.uint8)
    return out


SEVERITIES = [0, 1, 2, 3, 4]
tf = TT.Compose([TT.Resize((224, 224)), TT.ToTensor(),
                 TT.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD)])


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


print("loading index images...", flush=True)
idx_imgs = [cv2.imread(p) for _, p in index_paths]
q_src = {b: cv2.imread(first_img(by_base[b][0])) for b in query_bases}
print("done\n")


def run_arm(tag, lora):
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

    print(f"[{tag}] embedding index...", flush=True)
    DB = embed(idx_imgs)
    res = {}
    for sev in SEVERITIES:
        r = random.Random(args.seed * 100 + sev)
        qb = [b for b in query_bases if q_src[b] is not None]
        qs = [corrupt(q_src[b], sev, r) for b in qb]
        Q = embed(qs)
        t1 = t5 = 0
        for i, b in enumerate(qb):
            sims = DB @ Q[i]
            top = np.argpartition(-sims, 5)[:5]
            top = top[np.argsort(-sims[top])]
            names = IDX_BASE[top]
            t1 += names[0] == b
            t5 += b in set(names.tolist())
        lo, hi = wilson(t1, len(qb))
        res[sev] = {"n": len(qb), "top1": t1, "top5": t5,
                    "top1_pct": 100 * t1 / len(qb), "top5_pct": 100 * t5 / len(qb),
                    "ci": [lo, hi]}
        print(f"[{tag}] sev {sev}: top1 {100*t1/len(qb):>5.1f}% "
              f"[{lo:.1f},{hi:.1f}]  top5 {100*t5/len(qb):>5.1f}%  (n={len(qb)})",
              flush=True)
    del ex
    return res


arms = {"base": run_arm("base", None)}
if args.lora:
    arms["lora"] = run_arm("lora", args.lora)

print("\n=== summary ===")
hdr = f"{'sev':>4} {'n':>5} " + "".join(f"{a+' top1':>20}" for a in arms)
print(hdr); print("-" * len(hdr))
for sev in SEVERITIES:
    line = f"{sev:>4} {arms['base'][sev]['n']:>5} "
    for a in arms:
        d = arms[a][sev]
        line += f"{d['top1_pct']:>8.1f}% [{d['ci'][0]:>4.1f},{d['ci'][1]:>4.1f}]"
    print(line)

if "lora" in arms:
    print("\n=== base vs lora (paired difference per severity) ===")
    print(f"{'sev':>4} {'base':>8} {'lora':>8} {'delta':>8} {'significant?':>13}")
    print("-" * 46)
    for sev in SEVERITIES:
        b, l = arms["base"][sev], arms["lora"][sev]
        # CIs overlapping => not distinguishable at this n
        sig = "yes" if (l["ci"][0] > b["ci"][1] or b["ci"][0] > l["ci"][1]) else "no"
        print(f"{sev:>4} {b['top1_pct']:>7.1f}% {l['top1_pct']:>7.1f}% "
              f"{l['top1_pct']-b['top1_pct']:>+7.1f}pp {sig:>13}")

json.dump({"config": vars(args), "arms": arms},
          open(os.path.join(OUT, "scaled_eval.json"), "w"), indent=2)
print(f"\nwrote {os.path.join(OUT, 'scaled_eval.json')}")
print(f"\nOne sample is worth {100/args.n:.2f}pp here, versus 1.92pp on the 52-crop set.")
