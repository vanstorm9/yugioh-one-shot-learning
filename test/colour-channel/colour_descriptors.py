"""
Illuminant-robust colour descriptors for card art.

DINOv2 is close to colour-blind by construction: a 180 degree hue rotation moves
its embedding only from 1.000 to 0.9695, less than two unrelated cards differ
(p99 = 0.44 centred).  Colour is also the most blur-robust signal measured --
0.9970 self-similarity across the blur gap against DINOv2's 0.8416 -- so it
carries information the embedding discards, in exactly the regime where the
embedding fails.

Raw Lab colour nonetheless nearly failed on real photographs (best fusion weight
only 10%, pure colour 0% on video) because lighting, white balance and glare move
the raw values more than card identity does.  These variants each try to quotient
out the illuminant so that "this hue under a warm lamp" and "this hue in
daylight" land in the same place.
"""

import numpy as np
import cv2

ART = (0.19, 0.68, 0.09, 0.91)
GRID = 6


def art_region(card):
    h, w = card.shape[:2]
    return card[int(ART[0] * h):int(ART[1] * h), int(ART[2] * w):int(ART[3] * w)]


def _grid(img, n=GRID):
    return cv2.resize(img, (n, n), interpolation=cv2.INTER_AREA)


def _norm(v):
    v = v.astype(np.float32).ravel()
    v = v - v.mean()
    return v / max(1e-9, float(np.linalg.norm(v)))


def desc_lab(card):
    """Raw Lab layout. Baseline: carries brightness, so lighting leaks in."""
    return _norm(_grid(cv2.cvtColor(art_region(card), cv2.COLOR_BGR2LAB)))


def desc_ab(card):
    """
    Lab chroma only, L discarded.

    This is the direct expression of "a given hue has a limited range once you
    stop caring how bright it is": dropping L removes the illuminant's dominant
    effect and keeps only where the colour sits on the opponent axes.
    """
    lab = cv2.cvtColor(art_region(card), cv2.COLOR_BGR2LAB)
    return _norm(_grid(lab[:, :, 1:]))


def desc_chroma(card):
    """rg-chromaticity: each channel over the pixel sum, so intensity cancels."""
    a = art_region(card).astype(np.float32) + 1.0
    s = a.sum(axis=2, keepdims=True)
    return _norm(_grid((a / s)[:, :, :2]))


def desc_greyworld(card):
    """
    Grey-world: divide each channel by its own mean before comparing.

    Assumes the average of a scene is achromatic, which is a reasonable
    approximation for a full card and removes a global colour cast.
    """
    a = art_region(card).astype(np.float32) + 1.0
    a = a / a.reshape(-1, 3).mean(axis=0)[None, None, :]
    return _norm(_grid(cv2.cvtColor(np.clip(a * 64, 0, 255).astype(np.uint8),
                                    cv2.COLOR_BGR2LAB)))


def desc_framewhite(card):
    """
    White-balance against the card's own border.

    The border is a known colour per card type, so the pixels just inside the
    card edge act as a reference patch: dividing by them cancels the illuminant
    without assuming anything about the artwork.
    """
    h, w = card.shape[:2]
    band = np.concatenate([
        card[int(0.02 * h):int(0.05 * h), :].reshape(-1, 3),
        card[int(0.95 * h):int(0.98 * h), :].reshape(-1, 3),
    ], axis=0).astype(np.float32)
    ref = np.maximum(1.0, np.percentile(band, 90, axis=0))
    a = art_region(card).astype(np.float32) / ref[None, None, :]
    return _norm(_grid(cv2.cvtColor(np.clip(a * 128, 0, 255).astype(np.uint8),
                                    cv2.COLOR_BGR2LAB)))


def desc_huehist(card):
    """Saturation-weighted hue histogram over a 2x2 layout: coarse but stable."""
    hsv = cv2.cvtColor(art_region(card), cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    out = []
    for gy in range(2):
        for gx in range(2):
            cell = hsv[gy * h // 2:(gy + 1) * h // 2, gx * w // 2:(gx + 1) * w // 2]
            hh = cv2.calcHist([cell], [0], None, [12], [0, 180],
                              accumulate=False).ravel()
            sat = cell[:, :, 1].mean()
            out.append(hh / max(1e-6, hh.sum()) * (sat / 128.0))
    return _norm(np.concatenate(out))


DESCRIPTORS = {
    "lab (raw)":      desc_lab,
    "ab (no L)":      desc_ab,
    "rg-chroma":      desc_chroma,
    "grey-world":     desc_greyworld,
    "frame-white":    desc_framewhite,
    "hue-hist":       desc_huehist,
}
