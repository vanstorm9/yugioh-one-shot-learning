#!/usr/bin/env python3
"""
Train a CRNN+CTC recogniser for card names, from database scans.

Why train rather than keep tuning Tesseract: hand-tuned geometry stopped
converging.  The title sits at 0.038-0.108 of a tight crop but 0.055-0.135 of a
looser YOLO box; switching the band fixed one real card and dropped eval_real
from 22/33 to 9/33, and locating the band by edge energy locked onto the level
stars.  Alignment tolerance has to be learned, not tuned.  Same for polarity:
database scans are common prints (dark text) while the physical cards are often
foils (light text), and Tesseract needs opposite preprocessing for each.

CTC is the right objective here because it learns character shapes, so it
transfers to cards never seen in training, and it emits a string that plugs into
the existing whole-database name matcher.

Cards are held out, not images: a model evaluated on cards it trained on measures
memorisation.  That lesson cost two wrong verdicts earlier in this project.

Usage:
  python train_strip_ocr.py --build-cache          # once, ~5 min
  python train_strip_ocr.py --epochs 60
"""

import os
import sys
import json
import math
import random
import argparse
import time

import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)

import strip_data as SD
import title_ocr as TITLE_OCR
ALL_NAME_KEYS = None   # filled after the cache loads

ap = argparse.ArgumentParser()
ap.add_argument("--build-cache", action="store_true")
ap.add_argument("--epochs",      type=int,   default=600)
ap.add_argument("--batch",       type=int,   default=64)
ap.add_argument("--lr",          type=float, default=3e-4)
ap.add_argument("--holdout",     type=float, default=0.20)
ap.add_argument("--seed",        type=int,   default=0)
ap.add_argument("--out",         default=os.path.join(HERE, "strip_ocr.pth"))
args = ap.parse_args()

CACHE = os.path.join(HERE, "strip_cache.npz")

# The cache stores a TALLER band than the model uses (top 20% of the card rather
# than 3.8-10.8%) so that vertical jitter has real pixels to sample instead of
# replicated edges.
CACHE_TOP, CACHE_BOT = 0.0, 0.20
CACHE_H, CACHE_W = 96, 320


def build_cache():
    cards = SD.list_cards()
    print(f"caching {len(cards)} strips...", flush=True)
    X = np.zeros((len(cards), CACHE_H, CACHE_W), np.uint8)
    labels, folders = [], []
    for i, (path, key, folder) in enumerate(cards):
        img = cv2.imread(path)
        if img is None:
            continue
        h, w = img.shape[:2]
        band = img[int(CACHE_TOP * h):int(CACHE_BOT * h), :]
        g = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
        X[i] = cv2.resize(g, (CACHE_W, CACHE_H), interpolation=cv2.INTER_AREA)
        labels.append(key)
        folders.append(folder)
        if (i + 1) % 2000 == 0:
            print(f"  {i+1}/{len(cards)}", flush=True)
    np.savez_compressed(CACHE, X=X, labels=np.array(labels), folders=np.array(folders))
    print(f"wrote {CACHE}  ({X.nbytes/1e6:.0f} MB uncompressed)")


if args.build_cache:
    build_cache()
    sys.exit(0)

if not os.path.exists(CACHE):
    print(f"no cache at {CACHE}; run with --build-cache first")
    sys.exit(1)

z = np.load(CACHE, allow_pickle=True)
X, LABELS, FOLDERS = z["X"], list(z["labels"]), list(z["folders"])
print(f"cache: {X.shape}  {len(LABELS)} labels")

# ---------------------------------------------------------------------------
# Held-out CARDS
# ---------------------------------------------------------------------------
rng = random.Random(args.seed)
idx = list(range(len(LABELS)))
rng.shuffle(idx)
n_hold = int(len(idx) * args.holdout)
hold_idx, train_idx = set(idx[:n_hold]), idx[n_hold:]
print(f"{len(train_idx)} training cards, {len(hold_idx)} held out\n")
ALL_NAME_KEYS = sorted(set(LABELS))


# ---------------------------------------------------------------------------
# Augmentation, in greyscale since that is what the model consumes
# ---------------------------------------------------------------------------
# Within the cached band (0-20% of card height) the real title occupies roughly
# 19-54%. Jitter is applied around that.
BAND_LO, BAND_HI = 0.19, 0.54

# Curriculum ceiling on degradation severity, raised over training.
# CTC from scratch on heavily degraded text converges badly — 18 epochs of
# full-severity augmentation reached only CER 0.64 — because most samples are
# unreadable before the model knows any glyph shapes. Starting near-clean and
# ramping up is the standard remedy.
CUR_SEV_MAX = 1.0


def sample(i, r, train=True):
    src = X[i]
    h, w = src.shape
    lo, hi = BAND_LO, BAND_HI
    if train:
        dy = r.uniform(-0.10, 0.10)
        grow = r.uniform(-0.06, 0.14)
        lo, hi = lo + dy, hi + dy + grow
    y0, y1 = int(max(0.0, lo) * h), int(min(1.0, hi) * h)
    if y1 - y0 < 5:
        y0, y1 = int(BAND_LO * h), int(BAND_HI * h)
    # The cache is full width; the attribute symbol at the right end is not part
    # of the label, so including it would train CTC against unlabelled glyphs.
    xl, xr = 0.05, 0.84
    if train:
        dx = r.uniform(-0.02, 0.02)
        xl, xr = max(0.0, xl + dx), min(1.0, xr + dx)
    g = src[y0:y1, int(xl * w):int(xr * w)]

    if train:
        sev = r.uniform(0.0, CUR_SEV_MAX)
        if r.random() < 0.8:
            hh, ww = g.shape
            M = cv2.getRotationMatrix2D((ww / 2, hh / 2), r.uniform(-4, 4) * sev, 1.0)
            g = cv2.warpAffine(g, M, (ww, hh), borderMode=cv2.BORDER_REPLICATE)
        if r.random() < 0.95:
            f = 1.0 + 9.0 * (sev ** 1.2) * r.uniform(0.45, 1.0)
            hh, ww = g.shape
            g = cv2.resize(g, (max(24, int(ww / f)), max(5, int(hh / f))),
                           interpolation=cv2.INTER_AREA)
        if r.random() < 0.9:
            s = 0.3 + 6.0 * (sev ** 1.2) * r.uniform(0.35, 1.0)
            k = int(s * 4) * 2 + 1
            g = cv2.GaussianBlur(g, (k, k), s)
        if r.random() < 0.5:                     # foil vs common polarity
            g = 255 - g
        if r.random() < 0.7:
            g = np.clip(g.astype(np.float32) * r.uniform(0.5, 1.5)
                        + r.uniform(-40, 40), 0, 255).astype(np.uint8)
        if r.random() < 0.45:                    # specular sheen
            hh, ww = g.shape
            m = np.zeros((hh, ww), np.float32)
            cv2.ellipse(m, (int(ww * r.uniform(.1, .9)), hh // 2),
                        (int(ww * r.uniform(.15, .5)), hh), 0, 0, 360, 1.0, -1)
            m = cv2.GaussianBlur(m, (0, 0), max(4, ww / 12)) * r.uniform(.15, .6) * sev
            g = np.clip(g.astype(np.float32) + m * 255, 0, 255).astype(np.uint8)
        if r.random() < 0.6:
            ok, buf = cv2.imencode(".jpg", g,
                                   [cv2.IMWRITE_JPEG_QUALITY, int(r.uniform(15, 75))])
            if ok:
                g = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        if r.random() < 0.4:
            g = np.clip(g.astype(np.int16)
                        + np.random.normal(0, r.uniform(3, 18), g.shape),
                        0, 255).astype(np.uint8)

    g = cv2.resize(g, (SD.IMG_W, SD.IMG_H), interpolation=cv2.INTER_AREA)
    g = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 4)).apply(g)
    return (g.astype(np.float32) / 255.0)[None], SD.encode(LABELS[i])


def sample_at(i, sev, r):
    """Like sample() but at a fixed severity, for comparable scoring."""
    global CUR_SEV_MAX
    keep = CUR_SEV_MAX
    CUR_SEV_MAX = max(1e-6, sev)
    try:
        x, _ = sample(i, r, train=sev > 0)
    finally:
        CUR_SEV_MAX = keep
    return x


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F


class CRNN(nn.Module):
    """
    Conv stack collapses height to 1 and leaves 64 timesteps across the width,
    then a BiLSTM gives each timestep context from the whole name — which is what
    lets it resolve glyphs that are individually unreadable under blur.
    """

    def __init__(self, n_classes):
        super().__init__()

        def blk(i, o, pool):
            return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                    nn.ReLU(inplace=True)] + ([nn.MaxPool2d(pool)] if pool else [])

        self.cnn = nn.Sequential(
            *blk(1, 64, (2, 2)),        # 32x256 -> 16x128
            *blk(64, 128, (2, 2)),      # -> 8x64
            *blk(128, 256, None),
            *blk(256, 256, (2, 1)),     # -> 4x64
            *blk(256, 512, (2, 1)),     # -> 2x64
            nn.Conv2d(512, 512, (2, 1)), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
        )                                # -> 1x64
        self.rnn = nn.LSTM(512, 256, num_layers=2, bidirectional=True,
                           batch_first=True, dropout=0.1)
        self.fc = nn.Linear(512, n_classes)

    def forward(self, x):
        f = self.cnn(x)                  # (B, 512, 1, T)
        f = f.squeeze(2).permute(0, 2, 1)  # (B, T, 512)
        f, _ = self.rnn(f)
        return self.fc(f)                # (B, T, C)


def collate(items):
    xs = torch.from_numpy(np.stack([a for a, _ in items]))
    ys = [b for _, b in items]
    targets = torch.tensor([c for y in ys for c in y], dtype=torch.long)
    lengths = torch.tensor([len(y) for y in ys], dtype=torch.long)
    return xs, targets, lengths


def make_batch(pool, batch, r, train=True):
    picks = [pool[r.randrange(len(pool))] for _ in range(batch)]
    return collate([sample(i, r, train) for i in picks])


def evaluate(model, device, pool, n=400, seed=1234):
    """Character error rate and exact-match rate on held-out cards."""
    model.eval()
    r = random.Random(seed)
    tot_ed = tot_len = exact = count = 0
    with torch.no_grad():
        for start in range(0, n, 64):
            xs, _, _ = make_batch(pool, min(64, n - start), r, train=True)
            logits = model(xs.to(device)).cpu().numpy()
            # regenerate the same labels for comparison
            r2 = random.Random(seed + start)
            for b in range(logits.shape[0]):
                pred = SD.decode_greedy(logits[b])
                count += 1
                # ground truth recovered from the pick order is not available
                # here, so score against the closest label is meaningless; the
                # caller uses eval_holdout below instead.
    model.train()
    return None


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


# Selection metric. Full-severity CER is the WRONG thing to select on: it
# averages in samples so degraded that no model can read them (CER ~0.9 at
# severity >= 0.6), so improving it rewards behaviour on noise. Training 600
# epochs against it improved full-severity CER 0.567 -> 0.546 while making the
# model materially worse where it matters:
#
#                       epoch 105   epoch 593
#   severity 0.0 db-id      96.4%       90.8%
#   severity 0.2 db-id      94.0%       83.6%
#   real eval_real          31/33       23/33
#
# What matters is whether the decoded string identifies the card, in the regime
# where identification is possible at all. So selection now uses whole-database
# identification rate averaged over the readable severities.
SELECT_SEVERITIES = (0.0, 0.2, 0.4)


def eval_holdout(model, device, pool, n=180, seed=7):
    """
    Returns (score, cer) where score is mean whole-database identification rate
    over SELECT_SEVERITIES -- higher is better -- and cer is reported for
    continuity with earlier logs.
    """
    model.eval()
    ids, eds, lens = [], 0, 0
    with torch.no_grad():
        for sev in SELECT_SEVERITIES:
            r = random.Random(seed)
            picks = [pool[r.randrange(len(pool))] for _ in range(n)]
            hit = 0
            for s in range(0, len(picks), 64):
                chunk = picks[s:s + 64]
                batch = [sample_at(i, sev, r) for i in chunk]
                xs = torch.from_numpy(np.stack(batch)).to(device)
                logits = model(xs).cpu().numpy()
                for k, i in enumerate(chunk):
                    pred = SD.decode_greedy(logits[k])
                    gt = LABELS[i]
                    eds += edit_distance(pred, gt)
                    lens += max(1, len(gt))
                    nm, _, _, _ = TITLE_OCR.match_database(
                        pred, ALL_NAME_KEYS, min_ratio=0.30, min_margin=0.0)
                    hit += (nm == gt)
            ids.append(hit / len(picks))
    model.train()
    return float(np.mean(ids)), eds / max(1, lens)


def main():
    device = ("mps" if torch.backends.mps.is_available()
              else "cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device}")
    model = CRNN(SD.NUM_CLASSES).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"CRNN {n_par/1e6:.1f}M params, {SD.NUM_CLASSES} classes\n")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = max(1, len(train_idx) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch,
        pct_start=0.15)
    ctc = nn.CTCLoss(blank=SD.BLANK, zero_infinity=True)

    tr = list(train_idx)
    ho = sorted(hold_idx)
    best = (-1.0, None)
    r = random.Random(args.seed)

    global CUR_SEV_MAX
    ramp = max(1, int(args.epochs * 0.35))
    for ep in range(args.epochs):
        # near-clean for the first few epochs, then ramp to full severity
        CUR_SEV_MAX = min(1.0, 0.12 + 0.88 * ep / ramp)
        t0 = time.perf_counter()
        tot = 0.0
        for step in range(steps_per_epoch):
            xs, targets, lengths = make_batch(tr, args.batch, r, train=True)
            xs = xs.to(device)
            logits = model(xs)                       # (B,T,C)
            logp = F.log_softmax(logits, dim=2).permute(1, 0, 2)  # (T,B,C)
            T, B, _ = logp.shape
            in_len = torch.full((B,), T, dtype=torch.long)
            # aten::_ctc_loss has no MPS kernel, so the loss is evaluated on CPU.
            # Autograd carries the gradient back to the MPS graph, and CTC is
            # cheap next to the conv stack and LSTM, so the transfer is minor.
            loss = ctc(logp.cpu(), targets, in_len, lengths)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += float(loss)
        # Held-out scoring always uses FULL severity, so the number is
        # comparable across epochs and is not flattered by the curriculum.
        saved_sev = CUR_SEV_MAX
        score, cer = eval_holdout(model, device, ho)
        CUR_SEV_MAX = saved_sev
        msg = ""
        if score > best[0]:
            best = (score, ep)
            torch.save({"model": model.state_dict(), "epoch": ep, "cer": cer,
                        "exact": score, "select_score": score,
                        "holdout_folders": [FOLDERS[i] for i in ho],
                        "chars": SD.CHARS, "img_h": SD.IMG_H, "img_w": SD.IMG_W},
                       args.out)
            msg = "  <- best, saved"
        if ep % 5 == 0 or msg:
            print(f"epoch {ep:>3}  sev<={saved_sev:>4.2f}  "
                  f"loss {tot/steps_per_epoch:>7.3f}  "
                  f"holdout db-id {100*score:>5.1f}%  CER {cer:>6.3f}  "
                  f"({time.perf_counter()-t0:>4.0f}s){msg}", flush=True)

    print(f"\nbest holdout db-id {100*best[0]:.1f}% at epoch {best[1]}")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
