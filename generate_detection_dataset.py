#!/usr/bin/env python3
"""
Generate a synthetic YOLO detection dataset for Yu-Gi-Oh card detection.

Each composite image places 1-4 random card scans onto a background with:

  Per-card  : random scale, rotation (±30°), mild perspective warp,
              specular glare highlight, drop shadow
  Occlusion : cards overlap each other; random dark-rectangle occluder (15%)
  Whole-img : brightness/contrast/saturation jitter, optional motion blur,
              random noise overlay

Table scenes (--table-frac) instead lay ~10-30 small cards into the zones of a
procedural or real playmat — sleeves, piles, Xyz material, defence-position
90° turns, angled-camera tilt, stage-light colour cast, haze, broadcast
down/up-scaling — so one detector covers close-up webcams and overhead
tournament streams alike.

Output structure (YOLO format, class 0 = "card", class 1 = "card_back";
--label-format obb writes oriented boxes, 4 normalised corners per line):
  detection_dataset/
    images/train/*.jpg   images/val/*.jpg
    labels/train/*.txt   labels/val/*.txt
    card.yaml

Usage:
  python generate_detection_dataset.py
  python generate_detection_dataset.py --n-train 5000 --n-val 800
  python generate_detection_dataset.py --bg-dir ./backgrounds   # use real bg photos
  python generate_detection_dataset.py --card-back-dir ./card_backs  # adds card_back class
  python generate_detection_dataset.py --table-frac 0.5 --label-format obb \
      --card-back-dir ./card_backs --img-size 1024  # mixed close-up + table scenes
"""

import os
import sys
import random
import argparse
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance
from concurrent.futures import ThreadPoolExecutor

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
IMG_SIZE         = 640
N_TRAIN          = 3000
N_VAL            = 500
CARDS_MIN        = 1
CARDS_MAX        = 4
CARD_SCALE_MIN   = 0.18    # card width as fraction of image width
CARD_SCALE_MAX   = 0.52
ROTATION_MAX     = 30      # degrees
GLARE_PROB       = 0.40
PERSPECTIVE_PROB = 0.60
SHADOW_PROB      = 0.55
OCCLUDER_PROB    = 0.15
MOTION_BLUR_PROB = 0.10
DEFOCUS_PROB     = 0.45
NOISE_PROB       = 0.30
JPEG_PROB        = 0.50
VIGNETTE_PROB    = 0.35
HAND_OCCLUDE_PROB = 0.50
COLOR_TEMP_PROB  = 0.40
CARD_BACK_PROB   = 0.30  # fraction of placed cards that use a card back (class 1)
MIN_VISIBLE_FRAC = 0.25    # skip label if < 25% of card is visible
WORKERS          = 8


# ---------------------------------------------------------------------------
# Background generation (procedural — no external images required)
# ---------------------------------------------------------------------------

def _make_background(w, h):
    """Return an (H, W, 3) BGR uint8 background."""
    style = random.choice(['felt', 'felt', 'wood', 'plain', 'plain', 'busy'])

    if style == 'felt':
        palette = [
            (34, 139, 34),   # green felt
            (0, 90, 160),    # blue playmat
            (150, 25, 25),   # red felt
            (30, 30, 30),    # dark mat
            (90, 60, 35),    # brown table cloth
        ]
        r, g, b = random.choice(palette)
        img = np.full((h, w, 3), [b, g, r], dtype=np.uint8)
        noise = np.random.randint(-28, 28, (h, w, 3), dtype=np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        img = cv2.GaussianBlur(img, (5, 5), 0)

    elif style == 'wood':
        brt = random.randint(80, 155)
        img = np.zeros((h, w, 3), dtype=np.float32)
        img[:, :, 0] = brt * 0.35    # B
        img[:, :, 1] = brt * 0.55    # G
        img[:, :, 2] = brt           # R  (warm tone)
        for _ in range(random.randint(30, 80)):
            y0 = random.randint(0, h)
            t  = random.randint(1, 8)
            img[y0:y0 + t] *= random.uniform(0.55, 0.95)
        img = np.clip(img, 0, 255).astype(np.uint8)
        img = cv2.GaussianBlur(img, (7, 7), 0)

    elif style == 'plain':
        r = random.randint(110, 230)
        g = random.randint(110, 230)
        b = random.randint(110, 230)
        img = np.full((h, w, 3), [b, g, r], dtype=np.uint8)
        noise = np.random.randint(-12, 12, (h, w, 3), dtype=np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    else:  # busy
        img = np.random.randint(40, 200, (h, w, 3), dtype=np.uint8)
        img = cv2.GaussianBlur(img, (71, 71), 0)

    # Soft directional gradient for depth variation
    if random.random() < 0.5:
        grad = np.linspace(0.82, 1.0, w, dtype=np.float32)
        if random.random() < 0.5:
            grad = grad[::-1]
        img = np.clip(img.astype(np.float32) * grad[np.newaxis, :, np.newaxis],
                      0, 255).astype(np.uint8)

    return img   # BGR


# ---------------------------------------------------------------------------
# Per-card augmentations
# ---------------------------------------------------------------------------

def _add_glare(card_rgb: np.ndarray) -> np.ndarray:
    """Overlay a soft specular highlight. Returns RGB uint8."""
    h, w = card_rgb.shape[:2]
    glare = np.zeros((h, w), dtype=np.float32)
    cx  = random.randint(w // 5, 4 * w // 5)
    cy  = random.randint(h // 5, 4 * h // 5)
    ax  = random.randint(w // 8, w // 2)
    ay  = random.randint(h // 8, h // 2)
    ang = random.randint(0, 180)
    cv2.ellipse(glare, (cx, cy), (ax, ay), ang, 0, 360, 1.0, -1)

    sigma = random.randint(20, 60)
    glare = cv2.GaussianBlur(glare, (sigma * 6 + 1, sigma * 6 + 1), sigma)
    glare *= random.uniform(0.30, 0.75)

    out = card_rgb.astype(np.float32) / 255.0
    out = np.clip(out + glare[:, :, np.newaxis], 0.0, 1.0)
    return (out * 255).astype(np.uint8)


def _add_perspective(rgba_np: np.ndarray, max_skew: float = 0.08):
    """Apply mild random perspective warp (RGBA in → (RGBA out, 3x3 matrix))."""
    h, w = rgba_np.shape[:2]
    s = max_skew
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([
        [w * random.uniform(0,   s),   h * random.uniform(0,   s)],
        [w * random.uniform(1-s, 1),   h * random.uniform(0,   s)],
        [w * random.uniform(1-s, 1),   h * random.uniform(1-s, 1)],
        [w * random.uniform(0,   s),   h * random.uniform(1-s, 1)],
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(rgba_np, M, (w, h),
                               borderMode=cv2.BORDER_CONSTANT,
                               borderValue=(0, 0, 0, 0)), M


def _drop_shadow(bg_pil: Image.Image, x, y, rw, rh) -> Image.Image:
    """Paint a blurred drop shadow beneath the card AABB."""
    offset = max(6, min(rw, rh) // 18)
    shadow = Image.new("RGBA", bg_pil.size, (0, 0, 0, 0))
    draw   = ImageDraw.Draw(shadow)
    draw.rectangle(
        [x + offset, y + offset,
         x + rw + offset, y + rh + offset],
        fill=(0, 0, 0, 110)
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=offset))
    composite = Image.alpha_composite(bg_pil.convert("RGBA"), shadow)
    return composite.convert("RGB")


def _add_defocus(img_np: np.ndarray) -> np.ndarray:
    """Gaussian defocus blur to simulate out-of-focus webcam capture."""
    sigma = random.uniform(1.0, 5.0)
    k = int(sigma * 4) * 2 + 1
    return cv2.GaussianBlur(img_np, (k, k), sigma)


def _add_vignette(img_np: np.ndarray) -> np.ndarray:
    """Darken corners to simulate webcam lens falloff."""
    h, w = img_np.shape[:2]
    Y, X = np.ogrid[:h, :w]
    cx, cy = w / 2, h / 2
    dist = np.sqrt(((X - cx) / cx) ** 2 + ((Y - cy) / cy) ** 2)
    strength = random.uniform(0.3, 0.7)
    mask = np.clip(1.0 - dist * strength, 0.2, 1.0).astype(np.float32)
    return np.clip(img_np.astype(np.float32) * mask[:, :, np.newaxis], 0, 255).astype(np.uint8)


def _add_jpeg_artifacts(img_np: np.ndarray) -> np.ndarray:
    """Re-encode at low JPEG quality to simulate webcam compression."""
    quality = random.randint(40, 85)
    _, buf = cv2.imencode('.jpg', img_np, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _skin_tone():
    """Return a random (R, G, B) skin tone from pale to dark brown."""
    r = random.randint(120, 230)
    g = int(r * random.uniform(0.55, 0.80))
    b = int(r * random.uniform(0.30, 0.55))
    return (r, g, b)


def _add_hand_occluder(bg_pil: Image.Image, card_box) -> Image.Image:
    """
    Simulate a hand holding a card.  Three styles are chosen randomly:

      'fingers'  — 3-5 finger strips entering from one edge (bottom/left/right)
      'grip'     — thumb strip on one side + finger strips on opposite side,
                   as if pinching the card between thumb and fingers
      'palm'     — wide palm block covering 25-45% of one edge, with optional
                   finger tips extending further

    All styles use the same skin-tone for a given call.
    """
    x1, y1, x2, y2 = card_box
    card_w = x2 - x1
    card_h = y2 - y1
    draw   = ImageDraw.Draw(bg_pil)
    tone   = _skin_tone()
    style  = random.choice(['fingers', 'fingers', 'grip', 'palm'])

    def _finger_strips(edge, n_fingers, depth_frac_range):
        """Draw n_fingers finger-width strips entering from edge."""
        # Penetration is along the edge normal, so it scales with card_w on left/right
        # (the card is ~1.46x taller than wide, so card_h there made a 0.35 "finger"
        # eat half the card width while the label still claimed a fully visible card).
        depth = int((card_h if edge in ('bottom', 'top') else card_w)
                    * random.uniform(*depth_frac_range))
        # Distribute fingers evenly with small gaps
        seg = card_w // n_fingers
        for i in range(n_fingers):
            fw = int(seg * random.uniform(0.45, 0.80))
            fx = x1 + i * seg + random.randint(0, max(1, seg - fw))
            if edge == 'bottom':
                draw.rectangle([fx, y2 - depth, fx + fw, y2], fill=tone)
            elif edge == 'top':
                draw.rectangle([fx, y1, fx + fw, y1 + depth], fill=tone)
            elif edge == 'left':
                fh = int(card_h / n_fingers * random.uniform(0.45, 0.80))
                fy = y1 + i * (card_h // n_fingers) + random.randint(0, max(1, card_h // n_fingers - fh))
                draw.rectangle([x1, fy, x1 + depth, fy + fh], fill=tone)
            else:  # right
                fh = int(card_h / n_fingers * random.uniform(0.45, 0.80))
                fy = y1 + i * (card_h // n_fingers) + random.randint(0, max(1, card_h // n_fingers - fh))
                draw.rectangle([x2 - depth, fy, x2, fy + fh], fill=tone)

    if style == 'fingers':
        edge = random.choice(['bottom', 'left', 'right'])
        n    = random.randint(3, 5)
        _finger_strips(edge, n, (0.10, 0.35))

    elif style == 'grip':
        # Thumb on one side, fingers on the opposite
        side_pair = random.choice([('left', 'right'), ('bottom', 'top')])
        thumb_depth = random.uniform(0.08, 0.18)
        finger_depth = random.uniform(0.12, 0.30)
        # Thumb: single wide strip
        # td is the penetration depth (along the edge normal), tw the strip length along
        # the edge; the two use opposite card dimensions. This was the wrong way round.
        td = int(card_w * thumb_depth) if side_pair[0] in ('left', 'right') else int(card_h * thumb_depth)
        tw = int(card_w * random.uniform(0.20, 0.45)) if side_pair[0] == 'bottom' else int(card_h * random.uniform(0.20, 0.45))
        if side_pair[0] == 'left':
            ty = y1 + random.randint(0, max(1, card_h - tw))
            draw.rectangle([x1, ty, x1 + td, ty + tw], fill=tone)
        elif side_pair[0] == 'right':
            ty = y1 + random.randint(0, max(1, card_h - tw))
            draw.rectangle([x2 - td, ty, x2, ty + tw], fill=tone)
        elif side_pair[0] == 'bottom':
            tx = x1 + random.randint(0, max(1, card_w - tw))
            draw.rectangle([tx, y2 - td, tx + tw, y2], fill=tone)
        else:  # top
            tx = x1 + random.randint(0, max(1, card_w - tw))
            draw.rectangle([tx, y1, tx + tw, y1 + td], fill=tone)
        # Fingers on opposite side
        _finger_strips(side_pair[1], random.randint(3, 4), (finger_depth, finger_depth + 0.10))

    else:  # palm — wide block with optional fingertips
        edge  = random.choice(['bottom', 'left', 'right'])
        depth = int((card_h if edge in ('bottom', 'top') else card_w) * random.uniform(0.25, 0.45))
        if edge == 'bottom':
            draw.rectangle([x1, y2 - depth, x2, y2], fill=tone)
            # Optional fingertips extending further
            if random.random() < 0.5:
                _finger_strips('bottom', random.randint(3, 5), (0.35, 0.55))
        elif edge == 'left':
            draw.rectangle([x1, y1, x1 + depth, y2], fill=tone)
        else:
            draw.rectangle([x2 - depth, y1, x2, y2], fill=tone)

    return bg_pil


def _add_color_temp(img_np: np.ndarray) -> np.ndarray:
    """Shift white balance warm or cool to simulate room lighting."""
    img = img_np.astype(np.float32)
    if random.random() < 0.5:  # warm
        img[:, :, 2] = np.clip(img[:, :, 2] * random.uniform(1.05, 1.20), 0, 255)  # R (BGR)
        img[:, :, 0] = np.clip(img[:, :, 0] * random.uniform(0.80, 0.95), 0, 255)  # B
    else:  # cool
        img[:, :, 0] = np.clip(img[:, :, 0] * random.uniform(1.05, 1.20), 0, 255)  # B
        img[:, :, 2] = np.clip(img[:, :, 2] * random.uniform(0.80, 0.95), 0, 255)  # R
    return img.astype(np.uint8)


# ---------------------------------------------------------------------------
# Label geometry
# ---------------------------------------------------------------------------

def _rotate_points(pts, angle, src_wh, dst_wh):
    """Map points through PIL's rotate(angle, expand=True): CCW about the centre,
    then re-centred on the expanded canvas."""
    t = np.deg2rad(angle)
    c, s = np.cos(t), np.sin(t)
    p = pts - np.float32(src_wh) / 2
    out = np.stack([p[:, 0] * c + p[:, 1] * s, -p[:, 0] * s + p[:, 1] * c], axis=1)
    return (out + np.float32(dst_wh) / 2).astype(np.float32)


def _visible_polygon(quad, img_w, img_h):
    """Part of a card quad inside the image, or None if < MIN_VISIBLE_FRAC shows."""
    quad = np.float32(quad)
    area = cv2.contourArea(quad)
    if area <= 1:
        return None
    frame = np.float32([[0, 0], [img_w, 0], [img_w, img_h], [0, img_h]])
    inter_area, inter = cv2.intersectConvexConvex(quad, frame)
    if inter is None or inter_area < area * MIN_VISIBLE_FRAC:
        return None
    return inter.reshape(-1, 2)


def _format_labels(objects, img_w, img_h, label_format):
    """YOLO lines: 'cls cx cy w h' (aabb) or 'cls x1 y1 ... x4 y4' (obb), normalised."""
    lines = []
    scale = np.float32([img_w, img_h])
    for cls, poly in objects:
        if label_format == "obb":
            # poly is the frame-clipped visible polygon, but minAreaRect re-expands to
            # the un-clipped card rect (the clipped polygon still touches all four of
            # its sides), so corners legitimately fall outside the image. Clipping them
            # per-coordinate is not a rigid move: it drags one corner sideways and the
            # quad stops being a rectangle, so ultralytics re-fits a wrong angle and
            # size and part of the visible card ends up outside the box. Fall back to
            # the visible polygon's axis-aligned box, which is in frame and still a rect.
            corners = cv2.boxPoints(cv2.minAreaRect(np.float32(poly))) / scale
            if (corners < 0).any() or (corners > 1).any():
                (x1, y1), (x2, y2) = poly.min(axis=0) / scale, poly.max(axis=0) / scale
                corners = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
            lines.append(f"{cls} " + " ".join(f"{v:.6f}" for v in corners.ravel()))
        else:
            (x1, y1), (x2, y2) = poly.min(axis=0) / scale, poly.max(axis=0) / scale
            lines.append(f"{cls} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} "
                         f"{x2 - x1:.6f} {y2 - y1:.6f}")
    return lines


# ---------------------------------------------------------------------------
# Table scenes: many small cards on a zoned playmat, as an overhead stream or
# a webcam pointed down at a duel sees them
# ---------------------------------------------------------------------------

TABLE_CARD_SCALE = (0.045, 0.12)   # card width as fraction of image width
TABLE_ZONE_FILL  = (0.35, 0.75)    # fraction of zones holding a card
TABLE_TILT_PROB  = 0.45            # whole-scene perspective (angled camera)
TABLE_REAL_MAT_PROB = 0.30         # --mat-dir photo instead of a procedural mat
TABLE_CAST_PROB  = 0.70            # stage-light colour cast
TABLE_HAZE_PROB  = 0.50
TABLE_RESAMPLE_PROB = 0.60         # broadcast down/up-scaling
SLEEVE_PROB      = 0.75
PILE_COUNT       = (1, 5)          # deck / graveyard / extra-deck piles
XYZ_PROB         = 0.12            # card with offset material cards under it


def _make_playmat(w, h, cell):
    """Marbled two-tone mat with white zone outlines. Returns BGR uint8."""
    def tone():
        return np.float32([random.randint(10, 200) for _ in range(3)])

    split_vertical = random.random() < 0.5
    left, right = tone(), (tone() if random.random() < 0.7 else None)
    img = np.empty((h, w, 3), np.float32)
    img[:] = left
    if right is not None:
        if split_vertical:
            img[:, w // 2:] = right
        else:
            img[h // 2:] = right

    marble = cv2.resize(np.random.rand(random.randint(4, 12), random.randint(4, 12)),
                        (w, h), interpolation=cv2.INTER_CUBIC)
    veins = cv2.GaussianBlur(np.random.rand(h, w).astype(np.float32), (0, 0), 3)
    texture = 0.75 + 0.35 * marble + 0.25 * (veins - veins.mean())
    img *= texture[..., None]

    # Zone grid: one block of rows per player, mirrored about the centre line
    cw, ch = cell
    cols = max(3, min(7, int(w / (cw * random.uniform(1.15, 1.45)))))
    rows = random.randint(2, 3)
    gap_x = (w - cols * cw) / (cols + 1)
    line = tuple(float(random.randint(170, 255)) for _ in range(3))
    zones = []
    for player in (0, 1):
        for r in range(rows):
            for c in range(cols):
                x0 = gap_x + c * (cw + gap_x)
                y_off = ch * 1.25 * r + ch * 0.25
                y0 = (h / 2 + y_off) if player == 0 else (h / 2 - y_off - ch)
                if 0 <= y0 and y0 + ch <= h:
                    zones.append((x0, y0))
                    cv2.rectangle(img, (int(x0), int(y0)), (int(x0 + cw), int(y0 + ch)),
                                  line, random.choice([1, 1, 2]))
    if not split_vertical and random.random() < 0.5:
        img = np.ascontiguousarray(np.rot90(img))
        zones = [(y, w - x - cw) for x, y in zones]   # zone corner after rot90
    return np.clip(img, 0, 255).astype(np.uint8), zones


def _sleeve(card_bgr):
    """Add a sleeve border, often with a glossy sheen. BGR in, BGR out."""
    h, w = card_bgr.shape[:2]
    b = max(2, int(w * random.uniform(0.025, 0.06)))
    colour = [random.randint(0, 220) for _ in range(3)]
    out = cv2.copyMakeBorder(card_bgr, b, b, b, b, cv2.BORDER_CONSTANT, value=colour)
    if random.random() < 0.5:
        out = cv2.cvtColor(_add_glare(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)), cv2.COLOR_RGB2BGR)
    return out


def _paste(canvas, card_bgr, centre, angle):
    """Alpha-composite card_bgr rotated by angle (deg, CCW) at centre. Returns its quad."""
    h, w = card_bgr.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    M[:, 2] += np.float32(centre) - np.float32([w / 2, h / 2])
    H, W = canvas.shape[:2]
    warped = cv2.warpAffine(card_bgr, M, (W, H), flags=cv2.INTER_LINEAR)
    alpha = cv2.warpAffine(np.ones((h, w), np.float32), M, (W, H))[..., None]
    canvas[:] = (canvas * (1 - alpha) + warped * alpha).astype(np.uint8)
    quad = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    return cv2.transform(quad[None], M)[0]


def _generate_table(card_paths, img_w, img_h, mat_paths=None, card_back_paths=None,
                    forced_card=None):
    """One table scene. Returns (bgr, objects) like _generate_one."""
    card_w = int(img_w * random.uniform(*TABLE_CARD_SCALE))
    card_h = int(card_w * 86 / 59)
    sleeved = random.random() < SLEEVE_PROB
    cell = (int(card_h * 1.08), int(card_h * 1.08))   # zones fit a card either way

    if mat_paths and random.random() < TABLE_REAL_MAT_PROB:
        mat = cv2.resize(cv2.imread(random.choice(mat_paths)), (img_w, img_h))
        _, zones = _make_playmat(img_w, img_h, cell)   # geometry only
    else:
        mat, zones = _make_playmat(img_w, img_h, cell)
    canvas = mat.copy()

    def load(path):
        img = cv2.imread(path)
        if img is None:
            return None
        img = cv2.resize(img, (card_w, card_h), interpolation=cv2.INTER_AREA)
        return _sleeve(img) if sleeved else img

    def pick():
        if card_back_paths and random.random() < CARD_BACK_PROB:
            return 1, random.choice(card_back_paths)
        return 0, random.choice(card_paths)

    # The camera's view of the table fixes a base orientation; defence-position
    # cards turn a further 90 degrees.
    base = random.choice([0, 90, 180, 270])
    objects = []
    random.shuffle(zones)
    n_fill = int(len(zones) * random.uniform(*TABLE_ZONE_FILL))
    for k, (zx, zy) in enumerate(zones[:max(1, n_fill)]):
        cls, path = (0, forced_card) if (k == 0 and forced_card) else pick()
        card = load(path)
        if card is None:
            continue
        angle = base + (90 if random.random() < 0.3 else 0) + random.uniform(-7, 7)
        centre = (zx + cell[0] / 2 + random.uniform(-3, 3), zy + cell[1] / 2 + random.uniform(-3, 3))
        if random.random() < XYZ_PROB:
            for m in range(random.randint(1, 2)):
                under = load(random.choice(card_paths))
                if under is not None:
                    off = card_w * 0.08 * (m + 1)
                    _paste(canvas, under, (centre[0] + off, centre[1] - off), angle)
        objects.append((cls, _paste(canvas, card, centre, angle)))

    # Piles: a stack of offset sleeve edges topped by a back or a face-up card
    for _ in range(random.randint(*PILE_COUNT)):
        centre = (random.uniform(0.05, 0.95) * img_w, random.uniform(0.05, 0.95) * img_h)
        cls, path = pick() if random.random() < 0.6 else (0, random.choice(card_paths))
        top = load(path)
        if top is None:
            continue
        angle = base + random.uniform(-10, 10)
        edge = np.full_like(top, random.randint(20, 90))
        depth = random.randint(3, 14)
        for d in range(depth, 0, -1):
            _paste(canvas, edge, (centre[0] + d * 0.6, centre[1] + d * 0.6), angle)
        objects.append((cls, _paste(canvas, top, centre, angle)))

    # A hand reaching into the scene
    if objects and random.random() < HAND_OCCLUDE_PROB * 0.5:
        poly = random.choice(objects)[1]
        (x1, y1), (x2, y2) = poly.min(axis=0), poly.max(axis=0)
        pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        box = tuple(int(v) for v in (x1, y1, x2, y2))
        canvas = cv2.cvtColor(np.array(_add_hand_occluder(pil, box)),
                              cv2.COLOR_RGB2BGR)

    # Angled camera rather than straight overhead
    if random.random() < TABLE_TILT_PROB:
        s = random.uniform(0.04, 0.18)
        src = np.float32([[0, 0], [img_w, 0], [img_w, img_h], [0, img_h]])
        dst = src + np.float32([[img_w * s, 0], [-img_w * s, 0], [0, 0], [0, 0]]) \
                  * random.uniform(0.6, 1.0)
        M = cv2.getPerspectiveTransform(src, dst)
        # REPLICATE, not REFLECT: the tilt leaves two triangles (up to ~18% of the frame at
        # s=0.18) outside the warped rectangle, and reflecting mirrors whatever sits near the
        # mat's side edge into them - a card-shaped, card-textured object with no label, i.e.
        # the detector is taught to suppress a card there. Replicating smears the edge column.
        canvas = cv2.warpPerspective(canvas, M, (img_w, img_h), borderMode=cv2.BORDER_REPLICATE)
        objects = [(c, cv2.perspectiveTransform(q[None], M)[0]) for c, q in objects]

    canvas = _table_capture(canvas)
    visible = []
    for cls, quad in objects:
        poly = _visible_polygon(quad, img_w, img_h)
        if poly is not None:
            visible.append((cls, poly))
    return canvas, visible


def _table_capture(bgr):
    """Stage lighting and broadcast capture: colour cast, haze, spotlight falloff,
    down/up-scaling, blur, JPEG."""
    img = bgr.astype(np.float32)
    h, w = img.shape[:2]
    if random.random() < TABLE_CAST_PROB:
        img *= np.float32([random.uniform(0.65, 1.3) for _ in range(3)])
    if random.random() < TABLE_HAZE_PROB:
        a = random.uniform(0.08, 0.35)
        img = img * (1 - a) + np.float32([random.randint(60, 200)] * 3) * a
    if random.random() < 0.5:
        Y, X = np.ogrid[:h, :w]
        cx, cy = random.uniform(0.2, 0.8) * w, random.uniform(0.2, 0.8) * h
        d = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2) / max(w, h)
        img *= np.clip(1.15 - d * random.uniform(0.3, 0.9), 0.45, 1.15)[..., None]
    img = np.clip(img, 0, 255).astype(np.uint8)
    if random.random() < TABLE_RESAMPLE_PROB:
        f = random.uniform(0.35, 0.8)
        small = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if random.random() < MOTION_BLUR_PROB:
        k = random.choice([3, 5, 7])
        K = np.zeros((k, k), np.float32)
        K[k // 2] = 1.0 / k
        K = cv2.warpAffine(K, cv2.getRotationMatrix2D((k // 2, k // 2), random.uniform(0, 180), 1), (k, k))
        img = cv2.filter2D(img, -1, K)
    if random.random() < NOISE_PROB:
        img = np.clip(img.astype(np.int16) + np.random.randint(-15, 15, img.shape), 0, 255).astype(np.uint8)
    if random.random() < JPEG_PROB:
        img = _add_jpeg_artifacts(img)
    return img


# ---------------------------------------------------------------------------
# Core image generator
# ---------------------------------------------------------------------------

def _generate_one(card_paths, img_w, img_h, bg_paths=None, card_back_paths=None,
                  forced_card=None):
    """
    Build one synthetic image.
    Returns (bgr_np: ndarray, objects: list[(class, visible polygon)]).
    Class 0 = card front, class 1 = card back.
    forced_card: optional path placed as the first card (guarantees coverage).
    """
    # ---- Background ----
    if bg_paths and random.random() < 0.5:
        try:
            bg_pil = Image.open(random.choice(bg_paths)).convert("RGB")
            bg_pil = bg_pil.resize((img_w, img_h), Image.LANCZOS)
        except Exception:
            bg_pil = Image.fromarray(
                cv2.cvtColor(_make_background(img_w, img_h), cv2.COLOR_BGR2RGB))
    else:
        bg_pil = Image.fromarray(
            cv2.cvtColor(_make_background(img_w, img_h), cv2.COLOR_BGR2RGB))

    n_cards = random.randint(CARDS_MIN, CARDS_MAX)
    objects = []
    placed  = []   # (x1,y1,x2,y2) of each placed card for occluder logic

    for card_idx in range(n_cards):
        # First slot uses forced card if provided (coverage guarantee)
        if card_idx == 0 and forced_card is not None:
            card_class = 0
            card_path  = forced_card
        else:
            use_back = (card_back_paths and random.random() < CARD_BACK_PROB)
            pool = card_back_paths if use_back else card_paths
            card_class = 1 if use_back else 0
            card_path  = random.choice(pool)
        try:
            card_pil = Image.open(card_path).convert("RGB")
        except Exception:
            if card_idx == 0 and forced_card is not None:
                forced_card = None  # skip the forced slot, treat as random
            continue

        # Scale
        card_w = int(img_w * random.uniform(CARD_SCALE_MIN, CARD_SCALE_MAX))
        card_h = int(card_w * card_pil.height / card_pil.width)
        card_pil = card_pil.resize((card_w, card_h), Image.LANCZOS)

        # Glare (on RGB before alpha conversion)
        if random.random() < GLARE_PROB:
            card_pil = Image.fromarray(_add_glare(np.array(card_pil)))

        # RGBA with fully opaque alpha
        card_rgba = card_pil.convert("RGBA")
        card_rgba.putalpha(255)

        # Card corners, tracked through every warp for the label
        quad = np.float32([[0, 0], [card_w, 0], [card_w, card_h], [0, card_h]])

        # Perspective warp (preserves alpha)
        if random.random() < PERSPECTIVE_PROB:
            warped, M = _add_perspective(np.array(card_rgba))
            card_rgba = Image.fromarray(warped, "RGBA")
            quad = cv2.perspectiveTransform(quad[None], M)[0]

        # Rotation — expand=True grows canvas; corners become transparent
        angle       = random.uniform(-ROTATION_MAX, ROTATION_MAX)
        card_rotated = card_rgba.rotate(angle, expand=True, resample=Image.BICUBIC)
        rw, rh      = card_rotated.size
        quad = _rotate_points(quad, angle, (card_w, card_h), (rw, rh))

        # Random placement (allow up to 40% off-screen on any edge)
        margin = 0.40
        x = random.randint(int(-rw * margin), int(img_w - rw * (1 - margin)))
        y = random.randint(int(-rh * margin), int(img_h - rh * (1 - margin)))
        quad = quad + np.float32([x, y])

        visible = _visible_polygon(quad, img_w, img_h)
        if visible is None:
            continue
        vx1, vy1 = visible.min(axis=0)
        vx2, vy2 = visible.max(axis=0)

        # Drop shadow (drawn under the card)
        if random.random() < SHADOW_PROB:
            bg_pil = _drop_shadow(bg_pil, x, y, rw, rh)

        # Composite card onto background
        bg_pil.paste(card_rotated, (x, y), card_rotated)

        objects.append((card_class, visible))
        placed.append((int(vx1), int(vy1), int(vx2), int(vy2)))

    # ---- Random dark occluder ----
    if placed and random.random() < OCCLUDER_PROB:
        bx1, by1, bx2, by2 = random.choice(placed)
        bw_b = bx2 - bx1
        bh_b = by2 - by1
        ox1 = int(bx1 + bw_b * random.uniform(0.0, 0.5))
        oy1 = int(by1 + bh_b * random.uniform(0.0, 0.5))
        ox2 = int(ox1 + bw_b * random.uniform(0.15, 0.55))
        oy2 = int(oy1 + bh_b * random.uniform(0.15, 0.55))
        draw = ImageDraw.Draw(bg_pil)
        fill = tuple(random.randint(0, 50) for _ in range(3))
        draw.rectangle([ox1, oy1, ox2, oy2], fill=fill)

    # ---- Skin-toned hand occluder ----
    if placed and random.random() < HAND_OCCLUDE_PROB:
        bg_pil = _add_hand_occluder(bg_pil, random.choice(placed))

    # ---- Whole-image augmentations ----
    bg_pil = ImageEnhance.Brightness(bg_pil).enhance(random.uniform(0.55, 1.45))
    bg_pil = ImageEnhance.Contrast(bg_pil).enhance(random.uniform(0.65, 1.35))
    bg_pil = ImageEnhance.Color(bg_pil).enhance(random.uniform(0.55, 1.45))

    bg_np = np.array(bg_pil)  # RGB uint8

    if random.random() < NOISE_PROB:
        noise = np.random.randint(-22, 22, bg_np.shape, dtype=np.int16)
        bg_np = np.clip(bg_np.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    if random.random() < MOTION_BLUR_PROB:
        ksize = random.choice([5, 7, 9, 11])
        K     = np.zeros((ksize, ksize), dtype=np.float32)
        K[ksize // 2, :] = 1.0 / ksize
        rot_M = cv2.getRotationMatrix2D(
            (ksize // 2, ksize // 2), random.uniform(0, 180), 1)
        K     = cv2.warpAffine(K, rot_M, (ksize, ksize))
        bg_np = cv2.filter2D(bg_np, -1, K)

    # Convert to BGR for cv2 operations below
    bgr = cv2.cvtColor(bg_np, cv2.COLOR_RGB2BGR)

    if random.random() < DEFOCUS_PROB:
        bgr = _add_defocus(bgr)

    if random.random() < JPEG_PROB:
        bgr = _add_jpeg_artifacts(bgr)

    if random.random() < VIGNETTE_PROB:
        bgr = _add_vignette(bgr)

    if random.random() < COLOR_TEMP_PROB:
        bgr = _add_color_temp(bgr)

    return bgr, objects


# ---------------------------------------------------------------------------
# Dataset writer
# ---------------------------------------------------------------------------

def _write_yaml(out_dir, has_card_backs=False):
    path = os.path.join(out_dir, "card.yaml")
    with open(path, "w") as f:
        f.write(f"path: {os.path.abspath(out_dir)}\n")
        f.write("train: images/train\n")
        f.write("val:   images/val\n\n")
        if has_card_backs:
            f.write("nc: 2\n")
            f.write("names: ['card', 'card_back']\n")
        else:
            f.write("nc: 1\n")
            f.write("names: ['card']\n")
    return path


def _load_card_paths(card_db):
    paths = []
    for root, _, files in os.walk(card_db):
        for f in files:
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                paths.append(os.path.join(root, f))
    return paths


def generate_split(split, n, card_paths, out_dir, img_size, bg_paths, workers,
                   card_back_paths=None, min_appearances=0, table_frac=0.0,
                   mat_paths=None, label_format="aabb"):
    img_dir = os.path.join(out_dir, "images", split)
    lbl_dir = os.path.join(out_dir, "labels", split)
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)

    # Build coverage queue: each front card appears min_appearances times.
    # Pre-shuffle so each image gets a different card rather than alphabetical runs.
    guaranteed = []
    if min_appearances > 0:
        guaranteed = card_paths * min_appearances
        random.shuffle(guaranteed)
        if len(guaranteed) > n:
            n = len(guaranteed)
            print(f"  [{split}] expanded to {n} images to cover all cards "
                  f"×{min_appearances}", flush=True)

    # Pad with None so every image index has a slot (None = pure random)
    guaranteed += [None] * max(0, n - len(guaranteed))

    def _worker(idx):
        if random.random() < table_frac:
            img_np, objects = _generate_table(card_paths, img_size, img_size,
                                              mat_paths, card_back_paths,
                                              forced_card=guaranteed[idx])
        else:
            img_np, objects = _generate_one(card_paths, img_size, img_size,
                                            bg_paths, card_back_paths,
                                            forced_card=guaranteed[idx])
        labels = _format_labels(objects, img_size, img_size, label_format)
        stem = f"{split}_{idx:05d}"
        cv2.imwrite(os.path.join(img_dir, stem + ".jpg"), img_np,
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        with open(os.path.join(lbl_dir, stem + ".txt"), "w") as f:
            f.write("\n".join(labels))

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_worker, i) for i in range(n)]
        done = 0
        for fut in futures:
            fut.result()
            done += 1
            if done % 500 == 0 or done == n:
                print(f"  [{split}] {done}/{n}", flush=True)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Generate synthetic Yu-Gi-Oh YOLO detection dataset")
    ap.add_argument("--n-train",  type=int, default=N_TRAIN)
    ap.add_argument("--n-val",    type=int, default=N_VAL)
    ap.add_argument("--out",      type=str, default="./detection_dataset")
    ap.add_argument("--card-db",  type=str, default="./cardDatabaseFull")
    ap.add_argument("--bg-dir",        type=str, default=None,
                    help="Optional folder of real background photos")
    ap.add_argument("--card-back-dir", type=str, default=None,
                    help="Folder of card back images (adds card_back class 1)")
    ap.add_argument("--table-frac",   type=float, default=0.0,
                    help="Fraction of images that are table scenes (many small "
                         "cards on a zoned playmat) instead of close-ups.")
    ap.add_argument("--mat-dir",      type=str, default=None,
                    help="Optional folder of empty-playmat photos for table scenes")
    ap.add_argument("--label-format", choices=["aabb", "obb"], default="aabb",
                    help="obb = YOLO oriented boxes (train with `yolo obb train`)")
    ap.add_argument("--img-size",         type=int, default=IMG_SIZE)
    ap.add_argument("--workers",          type=int, default=WORKERS)
    ap.add_argument("--min-appearances",  type=int, default=3,
                    help="Guarantee every card appears at least this many times "
                         "in train (auto-expands --n-train if needed). 0 = off.")
    args = ap.parse_args()

    if not os.path.exists(args.card_db):
        print(f"ERROR: card database not found at {args.card_db}")
        sys.exit(1)

    print("Collecting card image paths...")
    card_paths = _load_card_paths(args.card_db)
    if not card_paths:
        print("ERROR: no images found in card database.")
        sys.exit(1)
    print(f"  {len(card_paths)} card front images found")

    bg_paths = None
    if args.bg_dir and os.path.isdir(args.bg_dir):
        bg_paths = [
            os.path.join(args.bg_dir, f)
            for f in os.listdir(args.bg_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ]
        print(f"  {len(bg_paths)} background images found in {args.bg_dir}")
    else:
        print("  Using procedural backgrounds (pass --bg-dir for real photos)")

    card_back_paths = None
    if args.card_back_dir and os.path.isdir(args.card_back_dir):
        card_back_paths = [
            os.path.join(args.card_back_dir, f)
            for f in os.listdir(args.card_back_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ]
        if card_back_paths:
            print(f"  {len(card_back_paths)} card back images found — enabling card_back class")
        else:
            print(f"  WARNING: --card-back-dir specified but no images found, skipping")
            card_back_paths = None
    else:
        print("  No card back dir — training single-class (card only)")

    mat_paths = None
    if args.mat_dir and os.path.isdir(args.mat_dir):
        mat_paths = [os.path.join(args.mat_dir, f) for f in os.listdir(args.mat_dir)
                     if f.lower().endswith(('.jpg', '.jpeg', '.png'))] or None

    os.makedirs(args.out, exist_ok=True)

    if args.min_appearances > 0:
        min_train = len(card_paths) * args.min_appearances
        print(f"\nCoverage mode: each card ≥{args.min_appearances}× in train")
        print(f"  {len(card_paths)} cards × {args.min_appearances} = "
              f"{min_train} guaranteed slots → "
              f"{'auto-expanding' if min_train > args.n_train else 'fits in'} "
              f"n_train={max(args.n_train, min_train)}")

    print(f"\nGenerating train + val images at {args.img_size}x{args.img_size}...")

    generate_split("train", args.n_train, card_paths, args.out,
                   args.img_size, bg_paths, args.workers, card_back_paths,
                   min_appearances=args.min_appearances, table_frac=args.table_frac,
                   mat_paths=mat_paths, label_format=args.label_format)
    generate_split("val",   args.n_val,   card_paths, args.out,
                   args.img_size, bg_paths, args.workers, card_back_paths,
                   min_appearances=0,  # val stays at fixed size, random sampling
                   table_frac=args.table_frac, mat_paths=mat_paths,
                   label_format=args.label_format)

    yaml_path = _write_yaml(args.out, has_card_backs=bool(card_back_paths))

    print(f"\nDone.  Dataset written to {os.path.abspath(args.out)}")
    print(f"YAML:  {yaml_path}")
    print()
    print("Next — train YOLOv8:")
    print(f"  pip install ultralytics")
    # A relative project= is nested under Ultralytics' global runs_dir (/opt/homebrew/runs here).
    task = "obb" if args.label_format == "obb" else "detect"
    base = "yolov8n-obb.pt" if task == "obb" else "yolov8n.pt"
    print(f"  yolo {task} train data={yaml_path} model={base} epochs=120 imgsz={args.img_size} "
          f"project={os.path.abspath(os.path.join('runs', task))}")
    print("  python model_registry.py add <run>/weights/best.pt <name> --metric real_ap50=<eval_detector AP50>")


if __name__ == "__main__":
    main()
