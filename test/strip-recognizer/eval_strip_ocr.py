#!/usr/bin/env python3
"""
Evaluate the trained strip recogniser.

A single full-severity CER hides the thing we care about, because it averages
readable strips together with strips that are genuinely a grey smear.  What
matters is where the model stops working, and whether it beats Tesseract on the
real strips that motivated the whole exercise.

Reported:
  1. CER and exact-match by degradation severity, on HELD-OUT cards
  2. Whole-database identification rate from the decoded string
  3. Head to head against Tesseract on real eval_real / eval_video strips,
     including the Arcana Knight Joker crops

Usage:
  python eval_strip_ocr.py
  python eval_strip_ocr.py --ckpt strip_ocr.pth
"""

import os
import sys
import json
import random
import argparse

import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)

import strip_data as SD
import title_ocr

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default=os.path.join(HERE, "strip_ocr.pth"))
ap.add_argument("--n",    type=int, default=250, help="held-out samples per bucket")
args = ap.parse_args()

import torch
import torch.nn as nn

# Rebuild the architecture used in training
class CRNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()

        def blk(i, o, pool):
            return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                    nn.ReLU(inplace=True)] + ([nn.MaxPool2d(pool)] if pool else [])

        self.cnn = nn.Sequential(
            *blk(1, 64, (2, 2)), *blk(64, 128, (2, 2)), *blk(128, 256, None),
            *blk(256, 256, (2, 1)), *blk(256, 512, (2, 1)),
            nn.Conv2d(512, 512, (2, 1)), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
        )
        self.rnn = nn.LSTM(512, 256, num_layers=2, bidirectional=True,
                           batch_first=True, dropout=0.1)
        self.fc = nn.Linear(512, n_classes)

    def forward(self, x):
        f = self.cnn(x).squeeze(2).permute(0, 2, 1)
        f, _ = self.rnn(f)
        return self.fc(f)


ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
device = ("mps" if torch.backends.mps.is_available() else "cpu")
model = CRNN(SD.NUM_CLASSES).to(device)
model.load_state_dict(ck["model"])
model.eval()
print(f"checkpoint epoch {ck['epoch']}  train-time CER {ck['cer']:.3f}  "
      f"exact {100*ck['exact']:.1f}%")
held = set(ck.get("holdout_folders", []))
print(f"{len(held)} held-out cards\n")


def edit_distance(a, b):
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


@torch.no_grad()
def read(strips):
    """strips: list of greyscale/BGR crops -> list of decoded strings."""
    xs = []
    for s in strips:
        g = cv2.cvtColor(s, cv2.COLOR_BGR2GRAY) if s.ndim == 3 else s
        g = cv2.resize(g, (SD.IMG_W, SD.IMG_H), interpolation=cv2.INTER_AREA)
        g = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 4)).apply(g)
        xs.append((g.astype(np.float32) / 255.0)[None])
    out = model(torch.from_numpy(np.stack(xs)).to(device)).cpu().numpy()
    return [SD.decode_greedy(out[i]) for i in range(out.shape[0])]


# ---------------------------------------------------------------------------
# 1. Held-out cards, stratified by severity
# ---------------------------------------------------------------------------
CACHE = os.path.join(HERE, "strip_cache.npz")
z = np.load(CACHE, allow_pickle=True)
X, LABELS, FOLDERS = z["X"], list(z["labels"]), list(z["folders"])
hold_rows = [i for i, f in enumerate(FOLDERS) if f in held]
print(f"{len(hold_rows)} held-out rows in cache")

BAND_LO, BAND_HI = 0.19, 0.54


def degrade_at(i, sev, r):
    src = X[i]
    h, w = src.shape
    g = src[int(BAND_LO * h):int(BAND_HI * h), int(0.05 * w):int(0.84 * w)]
    if sev <= 0:
        return g
    hh, ww = g.shape
    M = cv2.getRotationMatrix2D((ww / 2, hh / 2), r.uniform(-4, 4) * sev, 1.0)
    g = cv2.warpAffine(g, M, (ww, hh), borderMode=cv2.BORDER_REPLICATE)
    f = 1.0 + 9.0 * (sev ** 1.2) * r.uniform(0.45, 1.0)
    hh, ww = g.shape
    g = cv2.resize(g, (max(24, int(ww / f)), max(5, int(hh / f))),
                   interpolation=cv2.INTER_AREA)
    s = 0.3 + 6.0 * (sev ** 1.2) * r.uniform(0.35, 1.0)
    k = int(s * 4) * 2 + 1
    g = cv2.GaussianBlur(g, (k, k), s)
    if r.random() < 0.5:
        g = 255 - g
    return g


def sharp_at_input(g):
    x = cv2.resize(g, (SD.IMG_W, SD.IMG_H), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(x, cv2.CV_64F).var())


print("\n=== held-out cards by severity ===")
print(f"{'sev':>5} {'median sharp':>13} {'CER':>7} {'exact':>7} {'db-id':>7}")
print("-" * 46)
folders_all = sorted({title_ocr.card_name_key(f) for f in FOLDERS})
for sev in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
    r = random.Random(11)
    picks = [hold_rows[r.randrange(len(hold_rows))] for _ in range(args.n)]
    strips = [degrade_at(i, sev, r) for i in picks]
    preds = []
    for s in range(0, len(strips), 64):
        preds += read(strips[s:s + 64])
    ed = sum(edit_distance(p, LABELS[i]) for p, i in zip(preds, picks))
    tl = sum(max(1, len(LABELS[i])) for i in picks)
    ex = sum(p == LABELS[i] for p, i in zip(preds, picks))
    dbid = 0
    for p, i in zip(preds, picks):
        nm, ratio, mg, tr = title_ocr.match_database(p, folders_all,
                                                     min_ratio=0.30, min_margin=0.0)
        dbid += (nm == LABELS[i])
    ms = np.median([sharp_at_input(s) for s in strips])
    print(f"{sev:>5.1f} {ms:>13.0f} {ed/tl:>7.3f} {100*ex/len(picks):>6.1f}% "
          f"{100*dbid/len(picks):>6.1f}%")

# ---------------------------------------------------------------------------
# 2/3. Real strips, CRNN vs Tesseract
# ---------------------------------------------------------------------------
print("\n=== real strips: CRNN vs Tesseract (whole-database identification) ===")
print(f"{'set':<12} {'n':>4} {'CRNN id':>9} {'Tesseract id':>13}")
print("-" * 42)
for setname in ("eval_real", "eval_video"):
    mp = os.path.join(REPO, setname, "manifest.json")
    if not os.path.exists(mp):
        continue
    crnn_ok = tess_ok = n = 0
    for m in json.load(open(mp)):
        crop = cv2.imread(os.path.join(REPO, setname, "crops", m["file"]))
        if crop is None:
            continue
        gt = title_ocr.card_name_key(m["label"] + "-0-0")
        card, _ = title_ocr.rectify_card(crop)
        strip = title_ocr.title_strip(card)
        n += 1
        pred = read([strip])[0]
        nm, _, _, _ = title_ocr.match_database(pred, folders_all,
                                               min_ratio=0.30, min_margin=0.0)
        crnn_ok += (nm == gt)
        best = (None, 0.0)
        for d in title_ocr.read_title_candidates(strip):
            t_nm, t_r, _, _ = title_ocr.match_database(d, folders_all,
                                                       min_ratio=0.30, min_margin=0.0)
            if t_r > best[1]:
                best = (t_nm, t_r)
        tess_ok += (best[0] == gt)
    print(f"{setname:<12} {n:>4} {crnn_ok:>4}/{n:<4} {tess_ok:>7}/{n:<4}")

print("\n=== the Arcana Knight Joker crops specifically ===")
for f in ("f00190_d1.png", "f00400_d0.png", "f00440_d0.png",
          "f00470_d1.png", "f00480_d0.png"):
    p = os.path.join(REPO, "eval_video", "crops", f)
    if not os.path.exists(p):
        continue
    card, meth = title_ocr.rectify_card(cv2.imread(p))
    strip = title_ocr.title_strip(card)
    pred = read([strip])[0]
    nm, ratio, mg, _ = title_ocr.match_database(pred, folders_all,
                                                min_ratio=0.30, min_margin=0.0)
    hit = "YES" if nm == "ARCANAKNIGHTJOKER" else "no"
    print(f"  {f:<16} rect={meth:<12} read={pred[:24]!r:<26} -> {nm} "
          f"r={ratio:.3f} m={mg:+.3f}  {hit}")
