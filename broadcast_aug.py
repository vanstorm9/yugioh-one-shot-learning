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

# Card height in px, every 5th percentile, measured over all 99,137 mined broadcast crops
# (mine_broadcast_crops.py output, which is the detector's own framing at inference). A flat
# randint(80, 200) missed both tails: 6% of real crops are under 80 px and 23% are over 200,
# so the engine never rendered the small cards it is most likely to be wrong about, nor the
# close-ups it sees on table cams. The last bin is capped -- the real max is 1297 px, but the
# backbone resizes to 224, so rendering beyond ~512 only costs time.
_H_QUANTILES = [34, 72, 97, 116, 122, 127, 130, 134, 137, 140,
                144, 148, 151, 157, 165, 188, 232, 337, 387, 492, 512]

# The same, measured over the 2,534 card-shaped detections in the four AR recordings
# (recordings/live_*.json re-detected with the OBB detector and rectified as inference does).
# The overhead webcam sits much closer than a broadcast camera: AR cards are 259 px at the
# median against the broadcast 144, and nothing below ~100 px occurs at all. Rendering only
# the broadcast ladder meant every AR-scale card was UPSCALED to the backbone's 224 input
# while a real one is downscaled, so training never saw the detail level AR actually has --
# and 64% of card-shaped AR detections currently get a box but no label.
_AR_H_QUANTILES = [103, 154, 164, 186, 196, 209, 223, 236, 245, 251,
                   259, 267, 275, 282, 288, 293, 300, 311, 326, 351, 594]

# Share of renders drawn at AR/webcam scale rather than broadcast scale. Both domains ship
# (live.sh is the webcam, the mine is broadcast), so the engine has to cover both; the split
# favours broadcast because the pseudo-labelled real crops are all broadcast.
AR_SCALE_P = 0.35

# Share of renders turned upside down. A detector quad does not say which end of a card is the
# top, so a card played from the far side of the table rectifies inverted: 45-48% of the mined
# crops are, by two independent cues, while every gallery scan is upright. Rendering only
# upright cards left the synthetic half of the training set 0% inverted against a real half at
# ~46%, which is by far the largest render-to-reality gap -- every photometric axis measured
# (luminance, saturation, contrast, sharpness, blowout) is already covered or wider than real.
# Drop this toward recognize.ORIENT_MARGIN's ~19% abstention rate once the mine has been
# re-run with the rectifier that turns crops upright at detection time.
ROT180_P = 0.5


def _card_height(ar=False):
    """Draw a render height from the measured distribution, not a flat range."""
    q = _AR_H_QUANTILES if ar else _H_QUANTILES
    u = random.random() * (len(q) - 1)
    i = min(int(u), len(q) - 2)
    lo, hi = q[i], q[i + 1]
    return int(round(lo + (hi - lo) * (u - i)))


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


def _webcam_defects(img, H):
    """Overhead-webcam failures on a float32 crop whose card is H px tall.

    Magnitudes come from recordings/live_20261208_000505: camera pans move 20-60 px per frame
    on a ~250 px card, top-loaders throw sharp specular bands or wash the whole card toward
    white (the commonest buried miss), hands cross cards being placed.
    """
    ch, cw = img.shape[:2]
    if random.random() < 0.3:
        # Whole-card washout, toward a slightly COLOURED highlight rather than neutral white:
        # the AR crops that get a box but no label are mostly foil, washing out magenta or
        # cyan under the top-loader rather than to grey.
        a = random.uniform(0.4, 0.85)
        tint = np.float32([random.uniform(0.7, 1.0) for _ in range(3)])
        tint[random.randrange(3)] = 1.0
        img[:] = img * (1 - a) + random.uniform(225, 255) * tint * a
    if random.random() < 0.3:
        # Colour drain. Measured over recordings/live_20261214_223111_clean, every real AR
        # crop at h>=200 sits near saturation 44-50, while these renders came out at 62 with
        # washout alone -- the engine was systematically more colourful than the domain it is
        # meant to cover, for cards that classified and cards that did not alike. Note the
        # separation is in sharpness, not colour (gated lap 46 vs 65 at h 200-300), so this
        # closes a domain gap and is not by itself what distinguishes a miss.
        g = img.mean(axis=2, keepdims=True)
        img[:] = g + (img - g) * random.uniform(0.35, 0.85)
    if random.random() < 0.3:
        # Top-loader: a clear, lighter rim and one or two hard-edged specular bands.
        t = max(2, int(min(cw, ch) * random.uniform(0.03, 0.08)))
        rim = np.zeros((ch, cw), np.float32)
        cv2.rectangle(rim, (0, 0), (cw - 1, ch - 1), 1.0, t)
        img += rim[..., None] * random.uniform(20, 60)
        for _ in range(random.randint(1, 2)):
            band = np.zeros((ch, cw), np.float32)
            a, w = np.radians(random.uniform(0, 180)), random.uniform(0.05, 0.25) * max(cw, ch)
            c = np.float32([random.uniform(0, cw), random.uniform(0, ch)])
            d, n = np.float32([np.cos(a), np.sin(a)]) * 2 * max(cw, ch), np.float32([-np.sin(a), np.cos(a)]) * w / 2
            cv2.fillConvexPoly(band, np.int32([c - d - n, c + d - n, c + d + n, c - d + n]), 1.0)
            band = cv2.GaussianBlur(band, (0, 0), random.uniform(0.5, 2.0))
            img += band[..., None] * random.uniform(35, 110)
    if random.random() < 0.15:
        # A hand reaching in from one edge: skin-toned, soft-edged.
        m = np.zeros((ch, cw), np.float32)
        side = random.choice("lrtb")
        cx = {"l": 0, "r": cw, "t": random.uniform(0, cw), "b": random.uniform(0, cw)}[side]
        cy = {"t": 0, "b": ch, "l": random.uniform(0, ch), "r": random.uniform(0, ch)}[side]
        ax, ay = int(cw * random.uniform(0.15, 0.4)), int(ch * random.uniform(0.15, 0.4))
        cv2.ellipse(m, (int(cx), int(cy)), (ax, ay), random.uniform(0, 180), 0, 360, 1.0, -1)
        m = cv2.GaussianBlur(m, (0, 0), max(1.0, cw / 30))[..., None]
        skin = np.float32([random.uniform(120, 190), random.uniform(140, 205), random.uniform(180, 240)])
        img[:] = img * (1 - m) + skin * random.uniform(0.6, 1.1) * m
    if random.random() < 0.35:
        # Long motion streak, as a fraction of card height (pan p90 ~0.08, pans up to ~0.25).
        k = int(H * np.exp(random.uniform(np.log(0.02), np.log(0.25)))) | 1
        if k >= 3:
            K = np.zeros((k, k), np.float32)
            K[k // 2] = 1 / k
            K = cv2.warpAffine(K, cv2.getRotationMatrix2D((k // 2, k // 2), random.uniform(0, 180), 1), (k, k))
            img[:] = cv2.filter2D(img, -1, K)
    if random.random() < 0.15:
        # Card cut by the frame edge: the detector boxes only the visible part.
        f, side = random.uniform(0.15, 0.5), random.choice("lrtb")
        sl = {"l": np.s_[:, int(cw * f):], "r": np.s_[:, :cw - int(cw * f)],
              "t": np.s_[int(ch * f):, :], "b": np.s_[:ch - int(ch * f), :]}[side]
        img = cv2.resize(img[sl], (cw, ch))
    return img


def broadcast(scan_bgr, defects=False):
    """BGR scan -> BGR crop that looks like a padded detector crop from a broadcast frame.

    defects=True adds overhead-webcam failures (top-loader glare, hands, long motion blur,
    truncation) and draws AR_SCALE_P of renders at the webcam's much closer card scale;
    validation renders leave it off so scores stay comparable across rounds.
    """
    card = scan_bgr
    if random.random() < ROT180_P:
        # Before the sleeve and the tilt, so the border and the lighting land on top of the
        # flip exactly as they do on a real card played from the other side of the table.
        card = cv2.rotate(card, cv2.ROTATE_180)
    h0, w0 = card.shape[:2]

    # Sleeve: a thin coloured border with a slight sheen.
    t = max(2, int(w0 * random.uniform(0.015, 0.05)))
    col = np.array([random.randint(0, 255) for _ in range(3)], np.uint8)
    if random.random() < 0.5:
        col = (col * random.uniform(0.05, 0.35)).astype(np.uint8)
    card = cv2.copyMakeBorder(card, t, t, t, t, cv2.BORDER_CONSTANT, value=col.tolist())

    # Size on screen, then a small perspective tilt.
    ar = defects and random.random() < AR_SCALE_P
    H = _card_height(ar=ar)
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
    # Real crops keep more colour than the old ranges allowed (median saturation 70 vs 50).
    img = gray + (img - gray) * random.uniform(0.55, 1.15)
    if random.random() < 0.3:
        # Single-hue stage wash (purple/blue/red mats): luminance survives, chroma mostly doesn't.
        tint = np.array([random.uniform(0.5, 1.3) for _ in range(3)], np.float32)
        img = gray * tint * random.uniform(0.8, 1.1) + (img - gray) * random.uniform(0.15, 0.5)
    img = img * random.uniform(0.7, 1.0) + random.uniform(0, 50) * np.array(
        [random.uniform(0.3, 1.0) for _ in range(3)], np.float32)
    if random.random() < 0.3:
        g = np.zeros(img.shape[:2], np.float32)
        cv2.ellipse(g, (random.randrange(cw), random.randrange(ch)),
                    (random.randint(cw // 6, cw // 2), random.randint(ch // 6, ch // 2)),
                    random.randint(0, 180), 0, 360, 1.0, -1)
        g = cv2.GaussianBlur(g, (0, 0), max(1.0, cw / 8))
        img += g[..., None] * random.uniform(40, 140)
    # White balance, applied last because a camera ISP applies it last. The gain at the top of
    # this function was being undone by the additive terms above -- adding a similar constant to
    # R and to B pulls their ratio toward 1 -- so renders bottomed out at R/B 0.80 while real
    # crops reach 0.63 under a blue stage wash. That was the one photometric axis still missing.
    img *= np.array([random.uniform(0.72, 1.28) for _ in range(3)], np.float32)
    if defects:
        img = _webcam_defects(img, H)
    img = np.clip(img, 0, 255).astype(np.uint8)

    # Optics and transmission: blur, sensor noise, compression. Measured against the mined
    # crops, the old settings came out 5.5x softer than real broadcast footage by Laplacian
    # variance (28 vs 160) and half its high-frequency energy, i.e. training saw a harder
    # problem than inference. Blur and compression are eased to close that gap.
    if ar:
        # An AR card is soft however large it is: the overhead webcam sits ~30 cm off the mat
        # and hunts for focus, so all four recordings' card-shaped crops sit at Laplacian
        # variance ~47-56 where broadcast footage is ~157. Scaling renders up to AR size
        # without this left them 1.8x too sharp for the domain they are meant to cover.
        img = cv2.GaussianBlur(img, (0, 0), random.uniform(0.3, 1.1))
    elif random.random() < 0.45:
        img = cv2.GaussianBlur(img, (0, 0), random.uniform(0.2, 0.8))
    if random.random() < 0.12:
        k = random.choice([3, 5, 7])
        K = np.zeros((k, k), np.float32)
        K[k // 2] = 1 / k
        K = cv2.warpAffine(K, cv2.getRotationMatrix2D((k // 2, k // 2), random.uniform(0, 180), 1), (k, k))
        img = cv2.filter2D(img, -1, K)
    img = np.clip(img.astype(np.float32) + np.random.normal(0, random.uniform(0, 6), img.shape), 0, 255).astype(np.uint8)
    if random.random() < (0.35 if ar else 0.55):
        # Camera ISPs and stream encoders sharpen; a pipeline that only ever softens cannot
        # reach the edge contrast of real crops, which stayed ~3x sharper than these renders
        # even after the blur was eased. Applied before JPEG, as in the real signal chain.
        blur = cv2.GaussianBlur(img, (0, 0), random.uniform(0.8, 1.6))
        img = cv2.addWeighted(img, 1 + random.uniform(0.4, 1.3), blur, -random.uniform(0.4, 1.3), 0)
    q = random.randint(30, 85)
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
