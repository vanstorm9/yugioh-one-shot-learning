#!/usr/bin/env python3
"""
Diagnostic: does adding rotation-with-background-fill and a background margin to
the database side close the gap to webcam video crops?

Hypothesis: a YOLO box around a rotated card is axis-aligned, so it contains a
band of table/background on every side, and the card itself is tilted.  The
index is built from tight, upright scans, and the current rotation augmentation
uses BORDER_REFLECT_101 — which fills the corners with mirrored card art rather
than background, so it never produces that look.

For each ground-truth card we build several augmented variants of its clean scan
and report the best cosine similarity to the real video crops of that card.
A variant that scores clearly higher than 'clean' is worth adding to the index.

Usage:
  python diag_bg_margin.py
"""

# Allow running from this subdirectory: resolve everything against the repo root.
import os as _os, sys as _sys
_REPO = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
_sys.path.insert(0, _REPO)
_os.chdir(_REPO)

import os
import json
import random

import numpy as np
import cv2
import torch
import torch.nn.functional as F
from PIL import Image

from yugioh_utils import _dino_prep, DINOv2Extractor

CARD_DB = "cardDatabaseFull"
EVALSET = "eval_video"


def base_of(folder):
    p = folder.split("-")
    while p and p[-1].isdigit():
        p.pop()
    return "-".join(p).lower()


manifest = json.load(open(os.path.join(EVALSET, "manifest.json")))
folders = os.listdir(CARD_DB)
by_base = {}
for f in folders:
    by_base.setdefault(base_of(f), []).append(f)


def first_img(folder):
    d = os.path.join(CARD_DB, folder)
    for fn in sorted(os.listdir(d)):
        if fn.lower().endswith((".jpg", ".jpeg", ".png")):
            return os.path.join(d, fn)


extractor = DINOv2Extractor()


@torch.no_grad()
def embed_pil(pil):
    t = _dino_prep(pil).to(extractor.device)
    return extractor._pool(extractor.model(pixel_values=t).last_hidden_state)\
                    .squeeze(0).cpu().numpy()


# --- candidate database-side augmentations ---------------------------------
def aug_clean(pil, rng):
    return pil


def aug_rot_reflect(pil, rng):
    """Current behaviour: rotate, fill corners by reflecting card content."""
    img = np.array(pil)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-15, 15), 1.0)
    return Image.fromarray(cv2.warpAffine(img, M, (w, h),
                                          borderMode=cv2.BORDER_REFLECT_101))


def _bg_colour(rng):
    # Desk / table / playmat tones seen in webcam footage
    kind = rng.choice(["white", "grey", "warm", "dark"])
    if kind == "white":
        v = rng.randint(200, 255); return (v, v, rng.randint(200, 255))
    if kind == "grey":
        v = rng.randint(120, 200); return (v, v, v)
    if kind == "warm":
        return (rng.randint(180, 230), rng.randint(165, 215), rng.randint(140, 195))
    v = rng.randint(30, 90); return (v, v, v)


def aug_margin(pil, rng):
    """Paste the card on a background canvas — mimics a loose YOLO box."""
    img = np.array(pil)
    h, w = img.shape[:2]
    m = rng.uniform(0.04, 0.18)
    ph, pw = int(h * m), int(w * m)
    canvas = np.full((h + 2 * ph, w + 2 * pw, 3), _bg_colour(rng), np.uint8)
    canvas[ph:ph + h, pw:pw + w] = img
    return Image.fromarray(canvas)


def aug_rot_bg(pil, rng):
    """Rotate with a background-coloured fill instead of reflected card art."""
    img = np.array(pil)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-15, 15), 1.0)
    return Image.fromarray(cv2.warpAffine(
        img, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=_bg_colour(rng)))


def aug_margin_rot_bg(pil, rng):
    """Margin + rotation with background fill — the full 'card on a table' look."""
    pil = aug_margin(pil, rng)
    img = np.array(pil)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-15, 15), 1.0)
    return Image.fromarray(cv2.warpAffine(
        img, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=_bg_colour(rng)))


def aug_margin_rot_bg_blur(pil, rng):
    """As above plus defocus — webcam frames are rarely in focus."""
    pil = aug_margin_rot_bg(pil, rng)
    img = np.array(pil)
    s = rng.uniform(1.0, 3.5)
    k = int(s * 4) * 2 + 1
    return Image.fromarray(cv2.GaussianBlur(img, (k, k), s))


AUGS = {
    "clean":                aug_clean,
    "rot(reflect) [now]":   aug_rot_reflect,
    "margin":               aug_margin,
    "rot(bg-fill)":         aug_rot_bg,
    "margin+rot(bg)":       aug_margin_rot_bg,
    "margin+rot(bg)+blur":  aug_margin_rot_bg_blur,
}
N_DRAWS = 8          # random draws per augmentation, keep the best match

# Group the video crops by ground-truth card
groups = {}
for m in manifest:
    groups.setdefault(base_of(m["label"] + "-0-0"), []).append(m["file"])

print(f"{'card':<32} {'augmentation':<21} {'best_sim':>9} {'mean_sim':>9}")
print("-" * 74)

totals = {k: [] for k in AUGS}
for gt, files in sorted(groups.items()):
    if gt not in by_base:
        continue
    db_pils = [Image.open(first_img(f)).convert("RGB") for f in by_base[gt]]
    q_embs = [embed_pil(Image.fromarray(cv2.cvtColor(
        cv2.imread(os.path.join(EVALSET, "crops", f)), cv2.COLOR_BGR2RGB)))
        for f in files]
    Q = np.stack(q_embs)                                  # (nq, 768)

    for aname, afn in AUGS.items():
        rng = random.Random(0)
        cand = []
        for pil in db_pils:
            draws = 1 if aname == "clean" else N_DRAWS
            for _ in range(draws):
                cand.append(embed_pil(afn(pil, rng)))
        C = np.stack(cand)                                 # (nc, 768)
        sims = Q @ C.T                                     # (nq, nc)
        best_per_query = sims.max(axis=1)
        totals[aname].append(best_per_query)
        print(f"{gt:<32} {aname:<21} {best_per_query.max():>9.4f} "
              f"{best_per_query.mean():>9.4f}")
    print()

print(f"{'OVERALL':<32} {'augmentation':<21} {'mean_best_sim':>13}")
print("-" * 68)
rank = sorted(totals.items(), key=lambda kv: -np.concatenate(kv[1]).mean())
for aname, arrs in rank:
    print(f"{'':<32} {aname:<21} {np.concatenate(arrs).mean():>13.4f}")
print(f"\nBest: {rank[0][0]}  (clean baseline: "
      f"{np.concatenate(totals['clean']).mean():.4f})")
