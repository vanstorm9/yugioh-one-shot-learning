"""
Render an official card scan the way a tournament broadcast shows it: sleeved, slightly tilted,
lying on a playmat, ~60-190 px tall, under coloured stage light, blurred and video-compressed.

Backgrounds are real frames from the TRAINING split of the YouTube tournament clips only
(eval/heldout_all.txt videos are excluded), so no held-out pixels reach training.

  python broadcast_aug.py --build-pool          # sample background patches once
  python broadcast_aug.py --preview out.jpg     # render a grid to eyeball against real crops
"""
import argparse
import glob
import os
import random
import subprocess

import cv2
import numpy as np

ROOT = os.path.expanduser("~/data/yt_tournament")
POOL = os.path.join(ROOT, "cache", "broadcast_bg.npy")
_pool = None


def build_pool(n_per_clip=12, size=320, seed=0):
    held = set(open(os.path.join(ROOT, "eval", "heldout_all.txt")).read().split())
    rng = random.Random(seed)
    out = []
    for clip in sorted(glob.glob(os.path.join(ROOT, "clips", "*", "clip_*.mp4"))):
        if os.path.basename(os.path.dirname(clip)) in held:
            continue
        cap = cv2.VideoCapture(clip)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for _ in range(n_per_clip):
            cap.set(cv2.CAP_PROP_POS_FRAMES, rng.randrange(max(1, n)))
            ok, fr = cap.read()
            if not ok:
                continue
            h, w = fr.shape[:2]
            s = rng.randint(size // 2, size)
            x, y = rng.randrange(w - s), rng.randrange(h - s)
            out.append(cv2.resize(fr[y:y + s, x:x + s], (size, size), interpolation=cv2.INTER_AREA))
        cap.release()
    np.save(POOL, np.stack(out))
    print(f"{len(out)} background patches -> {POOL}")


def _bg():
    global _pool
    if _pool is None:
        _pool = np.load(POOL, mmap_mode="r")
    return np.array(_pool[random.randrange(len(_pool))])


def broadcast(scan_bgr):
    """BGR scan -> BGR crop that looks like a padded detector crop from a broadcast frame."""
    card = scan_bgr
    h0, w0 = card.shape[:2]

    # Sleeve: a thin coloured border with a slight sheen.
    t = max(2, int(w0 * random.uniform(0.015, 0.05)))
    col = np.array([random.randint(0, 255) for _ in range(3)], np.uint8)
    if random.random() < 0.5:
        col = (col * random.uniform(0.05, 0.35)).astype(np.uint8)
    card = cv2.copyMakeBorder(card, t, t, t, t, cv2.BORDER_CONSTANT, value=col.tolist())

    # Size on screen, then a small perspective tilt.
    H = random.randint(80, 200)
    W = max(8, int(round(H * card.shape[1] / card.shape[0])))
    card = cv2.resize(card, (W, H), interpolation=cv2.INTER_AREA)
    pad = random.uniform(0.04, 0.14)
    cw, ch = int(W * (1 + 2 * pad)), int(H * (1 + 2 * pad))
    ox, oy = (cw - W) / 2, (ch - H) / 2
    j = 0.06
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    dst = np.float32([[x + ox + random.uniform(-j, j) * W, y + oy + random.uniform(-j, j) * H] for x, y in src])
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(card, M, (cw, ch), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full((H, W), 255, np.uint8), M, (cw, ch))
    bg = cv2.resize(_bg(), (cw, ch), interpolation=cv2.INTER_AREA)
    m = (mask.astype(np.float32) / 255)[..., None]
    img = warped.astype(np.float32) * m + bg.astype(np.float32) * (1 - m)
    if random.random() < 0.3:
        # A neighbouring card overlapping one side, as in fanned or stacked zones.
        side, f = random.choice("lrtb"), random.uniform(0.08, 0.35)
        other = cv2.resize(_bg(), (cw, ch))
        sl = {"l": np.s_[:, :int(cw * f)], "r": np.s_[:, cw - int(cw * f):],
              "t": np.s_[:int(ch * f), :], "b": np.s_[ch - int(ch * f):, :]}[side]
        img[sl] = other[sl]

    # Stage light: per-channel gain (white balance), gamma, washed-out contrast, tint.
    img *= np.array([random.uniform(0.6, 1.4) for _ in range(3)], np.float32)
    img = 255 * (np.clip(img, 0, 255) / 255) ** random.uniform(0.7, 1.4)
    c = random.uniform(0.55, 1.0)
    img = (img - img.mean()) * c + img.mean() + random.uniform(-25, 25)
    gray = img.mean(axis=2, keepdims=True)
    img = gray + (img - gray) * random.uniform(0.3, 1.0)
    if random.random() < 0.3:
        # Single-hue stage wash (purple/blue/red mats): luminance survives, chroma mostly doesn't.
        tint = np.array([random.uniform(0.5, 1.3) for _ in range(3)], np.float32)
        img = gray * tint * random.uniform(0.8, 1.1) + (img - gray) * random.uniform(0.0, 0.3)
    img = img * random.uniform(0.7, 1.0) + random.uniform(0, 50) * np.array(
        [random.uniform(0.3, 1.0) for _ in range(3)], np.float32)
    if random.random() < 0.3:
        g = np.zeros(img.shape[:2], np.float32)
        cv2.ellipse(g, (random.randrange(cw), random.randrange(ch)),
                    (random.randint(cw // 6, cw // 2), random.randint(ch // 6, ch // 2)),
                    random.randint(0, 180), 0, 360, 1.0, -1)
        g = cv2.GaussianBlur(g, (0, 0), max(1.0, cw / 8))
        img += g[..., None] * random.uniform(40, 140)
    img = np.clip(img, 0, 255).astype(np.uint8)

    # Optics and transmission: blur, sensor noise, heavy compression.
    if random.random() < 0.7:
        img = cv2.GaussianBlur(img, (0, 0), random.uniform(0.3, 1.3))
    if random.random() < 0.2:
        k = random.choice([3, 5, 7])
        K = np.zeros((k, k), np.float32)
        K[k // 2] = 1 / k
        K = cv2.warpAffine(K, cv2.getRotationMatrix2D((k // 2, k // 2), random.uniform(0, 180), 1), (k, k))
        img = cv2.filter2D(img, -1, K)
    img = np.clip(img.astype(np.float32) + np.random.normal(0, random.uniform(0, 6), img.shape), 0, 255).astype(np.uint8)
    q = random.randint(12, 60)
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-pool", action="store_true")
    ap.add_argument("--preview")
    a = ap.parse_args()
    if a.build_pool:
        build_pool()
    if a.preview:
        scans = random.Random(1).sample(glob.glob("./cardDatabaseFull/*/*.jpg"), 16)
        tiles = [cv2.resize(broadcast(cv2.imread(p)), (112, 146)) for p in scans]
        cv2.imwrite(a.preview, np.vstack([np.hstack(tiles[i:i + 8]) for i in (0, 8)]))
