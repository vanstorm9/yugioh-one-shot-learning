"""
Training data for a card-name text recogniser.

The asset that makes this cheap: 14,692 database scans whose card name is known
from the folder name, so every title strip is labelled for free.

Why a text recogniser rather than metric learning on strips: CTC learns character
shapes, so it transfers to cards it never saw, and its output is a string that
plugs straight into the existing whole-database name matcher.  A metric-learned
strip encoder would instead have to memorise ~12k name images.

The augmentation is the important part.  Two failures in the hand-tuned pipeline
have to become learned invariances:

  polarity   the database scan of Arcana Knight Joker is the common print (black
             serif on light purple) while the physical card was a foil print
             (silver on dark purple).  Random inversion covers both.
  alignment  the title sits at 0.038-0.108 of a tight crop but 0.055-0.135 of a
             looser YOLO box.  No fixed band serves both, and locating the band
             by edge energy locked onto the level stars.  Random vertical offset
             makes the model tolerate the misalignment instead.

Blur, downscale and JPEG are calibrated to the measured real range: video strips
run 3-50 Laplacian variance against 200-2000 for scans.
"""

import os
import random

import numpy as np
import cv2

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Model input geometry. Strips are ~642x94, so 32x256 keeps the aspect roughly
# and gives 64 CTC timesteps for names up to ~30 characters.
IMG_H, IMG_W = 32, 256

# card_name_key() normalises to A-Z0-9, so that is the whole label alphabet.
CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
BLANK = 0                                   # CTC blank occupies index 0
CHAR_TO_IDX = {c: i + 1 for i, c in enumerate(CHARS)}
IDX_TO_CHAR = {i + 1: c for i, c in enumerate(CHARS)}
NUM_CLASSES = len(CHARS) + 1


def card_name_key(folder):
    """'Arcana-Knight-Joker-0-6150044' -> 'ARCANAKNIGHTJOKER'"""
    parts = folder.split("-")
    while parts and parts[-1].isdigit():
        parts.pop()
    return "".join(ch for ch in " ".join(parts).upper() if ch.isalnum())


def encode(text):
    return [CHAR_TO_IDX[c] for c in text if c in CHAR_TO_IDX]


def decode_greedy(logits):
    """logits: (T, C) numpy. Collapse repeats, drop blanks."""
    idx = logits.argmax(axis=1)
    out, prev = [], -1
    for i in idx:
        if i != prev and i != BLANK:
            out.append(IDX_TO_CHAR.get(int(i), ""))
        prev = i
    return "".join(out)


def list_cards(card_db=None):
    card_db = card_db or os.path.join(REPO, "cardDatabaseFull")
    out = []
    for f in sorted(os.listdir(card_db)):
        d = os.path.join(card_db, f)
        if not os.path.isdir(d):
            continue
        imgs = [x for x in sorted(os.listdir(d))
                if x.lower().endswith((".jpg", ".jpeg", ".png"))]
        if not imgs:
            continue
        key = card_name_key(f)
        if 3 <= len(key) <= 34:            # CTC needs the label to fit the width
            out.append((os.path.join(d, imgs[0]), key, f))
    return out


# ---------------------------------------------------------------------------
# Strip extraction with deliberate band jitter
# ---------------------------------------------------------------------------
def extract_strip(card_bgr, top=0.038, bot=0.108, left=0.050, right=0.840,
                  jitter=0.0, rng=None):
    """
    Crop the name band.  `jitter` shifts and grows the band by up to that
    fraction of card height, which is how the model learns to tolerate the
    framing differences that break a fixed band.
    """
    h, w = card_bgr.shape[:2]
    if jitter and rng:
        dy = rng.uniform(-jitter, jitter)
        grow = rng.uniform(-jitter * 0.4, jitter * 0.8)
        top, bot = top + dy, bot + dy + grow
        dx = rng.uniform(-0.02, 0.02)
        left, right = max(0.0, left + dx), min(1.0, right + dx)
    y0, y1 = int(max(0.0, top) * h), int(min(1.0, bot) * h)
    x0, x1 = int(left * w), int(right * w)
    if y1 - y0 < 4 or x1 - x0 < 16:
        y0, y1, x0, x1 = int(0.038 * h), int(0.108 * h), int(0.05 * w), int(0.84 * w)
    return card_bgr[y0:y1, x0:x1]


def degrade(strip, rng, severity=None):
    """
    Push a clean scan strip toward what real footage looks like.

    Ranges come from measurement: real video strips sit at 3-50 Laplacian
    variance where scans are 200-2000, cards appear at 350-500px wide rather
    than 642, and foil prints invert the text polarity.
    """
    img = strip
    # Severity is drawn uniformly so the model sees the whole operating range.
    # A first pass used uniform(0.15, 1.0) with milder ranges and produced strips
    # of median sharpness 279 — close to eval_real (213) but nothing like
    # eval_video (3.4), so only 17% of samples reached the regime that actually
    # fails.  The ranges below are set so roughly half land under 50.
    sev = rng.uniform(0.0, 1.0) if severity is None else severity

    # geometry: rotation, as left over from an imperfect rectify
    if rng.random() < 0.8:
        h, w = img.shape[:2]
        ang = rng.uniform(-4.0, 4.0) * sev
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

    # resolution loss is the dominant real degradation: a 642px scan strip
    # arrives as 350px from a YOLO box, and much less when the card is distant
    if rng.random() < 0.95:
        f = 1.0 + 12.0 * (sev ** 1.2) * rng.uniform(0.45, 1.0)
        h, w = img.shape[:2]
        img = cv2.resize(img, (max(20, int(w / f)), max(5, int(h / f))),
                         interpolation=cv2.INTER_AREA)

    if rng.random() < 0.9:
        s = 0.3 + 8.0 * (sev ** 1.2) * rng.uniform(0.35, 1.0)
        k = int(s * 4) * 2 + 1
        img = cv2.GaussianBlur(img, (k, k), s)

    # foil vs common print: invert so one model covers both polarities
    if rng.random() < 0.5:
        img = 255 - img

    # lighting and colour
    if rng.random() < 0.7:
        img = np.clip(img.astype(np.float32) * rng.uniform(0.55, 1.45)
                      + rng.uniform(-35, 35), 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        b = img.astype(np.float32)
        b[:, :, 0] *= rng.uniform(0.8, 1.25)
        b[:, :, 2] *= rng.uniform(0.8, 1.25)
        img = np.clip(b, 0, 255).astype(np.uint8)

    # specular sheen across the name, as foil under a lamp
    if rng.random() < 0.45:
        h, w = img.shape[:2]
        m = np.zeros((h, w), np.float32)
        cx = int(w * rng.uniform(0.1, 0.9))
        cv2.ellipse(m, (cx, h // 2), (int(w * rng.uniform(0.15, 0.5)), h),
                    0, 0, 360, 1.0, -1)
        m = cv2.GaussianBlur(m, (0, 0), max(4, w / 12)) * rng.uniform(0.15, 0.6) * sev
        img = np.clip(img.astype(np.float32) + m[:, :, None] * 255,
                      0, 255).astype(np.uint8)

    if rng.random() < 0.6:
        q = int(rng.uniform(18, 75))
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)

    if rng.random() < 0.4:
        img = np.clip(img.astype(np.int16)
                      + rng.normalvariate(0, 1) * 0
                      + np.random.normal(0, rng.uniform(3, 16), img.shape),
                      0, 255).astype(np.uint8)
    return img


def to_model_input(strip):
    """Greyscale, contrast-equalise, fixed size, [0,1] float, shape (1,H,W)."""
    g = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY) if strip.ndim == 3 else strip
    g = cv2.resize(g, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    g = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 4)).apply(g)
    return (g.astype(np.float32) / 255.0)[None, :, :]


def make_sample(path, key, rng, train=True):
    """One (input, label) pair straight from a database scan."""
    card = cv2.imread(path)
    if card is None:
        return None, None
    card = cv2.resize(card, (813, 1185))
    strip = extract_strip(card, jitter=0.030 if train else 0.0, rng=rng)
    if train:
        strip = degrade(strip, rng)
    return to_model_input(strip), encode(key)
