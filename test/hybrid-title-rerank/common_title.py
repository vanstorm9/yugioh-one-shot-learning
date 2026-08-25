"""
Shared helpers for the hybrid title-rerank tests.

Premise: the whole card is resized to 224x224 before DINOv2 sees it.  Database
scans are 813x1185, so the ~617x82 title strip is squeezed to about 170x15 — the
card name is destroyed.  Yet every stable confusion we measured is art-identical
and name-distinct (Kuriboh / Magikuriboh / Detonating Kuriboh, Monster Reborn /
Monster Reborn Reborn, Stardust Dragon / Stardust Spark Dragon).  So the name is
exactly the discriminating signal, and it is exactly what we throw away.

This module rectifies a card out of a crop and extracts the title strip at full
resolution, so a second stage can look at the name.

Rectification matters because in real footage the card is rotated inside its
axis-aligned YOLO box; a fixed fractional crop would slice the wrong region.
"""

import os
import sys

import numpy as np
import cv2

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

# Canonical card geometry, as fractions of a rectified card.
# Yu-Gi-Oh name line sits just below the top border; the right end is the
# attribute symbol, so we stop before it.
TITLE_TOP, TITLE_BOT = 0.038, 0.108
TITLE_LEFT, TITLE_RIGHT = 0.050, 0.840   # 0.84 measured best for OCR: 0.79 clips the last glyph

CARD_W, CARD_H = 813, 1185          # matches the database scans
CARD_ASPECT = CARD_W / CARD_H


def rectify_card(bgr, out_w=CARD_W, out_h=CARD_H):
    """
    Warp the card in `bgr` to a canonical upright rectangle.

    Returns (rectified, info).  info['method'] is:
      'quad'   a 4-corner card outline was found and perspective-corrected
      'rotrect'a rotated rectangle was found and rotation-corrected
      'passthrough'  nothing card-like found; the crop is used as-is

    'quad' is preferred: it removes perspective as well as rotation.
    """
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 7, 60, 60)

    # Card edges against a table are usually a strong closed contour.
    edges = cv2.Canny(gray, 30, 110)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:8]

    frame_area = h * w
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 0.25 * frame_area:
            break
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            src = _order_corners(approx.reshape(4, 2).astype(np.float32))
            # Reject wildly wrong aspect ratios (likely a desk edge, not a card)
            wa = np.linalg.norm(src[1] - src[0])
            wb = np.linalg.norm(src[2] - src[3])
            ha = np.linalg.norm(src[3] - src[0])
            hb = np.linalg.norm(src[2] - src[1])
            ar = ((wa + wb) / 2) / max(1e-6, (ha + hb) / 2)
            if 0.55 < ar < 0.90:
                dst = np.float32([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]])
                M = cv2.getPerspectiveTransform(src, dst)
                return cv2.warpPerspective(bgr, M, (out_w, out_h)), {"method": "quad"}

    # Fall back to the dominant rotated rectangle: fixes rotation, not perspective.
    thr = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    cnts, _ = cv2.findContours(thr, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(c) > 0.20 * frame_area:
            rect = cv2.minAreaRect(c)
            box = cv2.boxPoints(rect).astype(np.float32)
            src = _order_corners(box)
            wa = np.linalg.norm(src[1] - src[0])
            ha = np.linalg.norm(src[3] - src[0])
            if wa > 1 and ha > 1 and 0.45 < wa / ha < 1.0:
                dst = np.float32([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]])
                M = cv2.getPerspectiveTransform(src, dst)
                return cv2.warpPerspective(bgr, M, (out_w, out_h)), {"method": "rotrect"}

    return cv2.resize(bgr, (out_w, out_h)), {"method": "passthrough"}


def _order_corners(pts):
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.float32([
        pts[np.argmin(s)],      # tl
        pts[np.argmin(d)],      # tr
        pts[np.argmax(s)],      # br
        pts[np.argmax(d)],      # bl
    ])


def title_strip(card_bgr):
    """Crop the name line out of an already-rectified card."""
    h, w = card_bgr.shape[:2]
    y0, y1 = int(TITLE_TOP * h), int(TITLE_BOT * h)
    x0, x1 = int(TITLE_LEFT * w), int(TITLE_RIGHT * w)
    return card_bgr[y0:y1, x0:x1]


def prep_strip_for_dino(strip, size=224):
    """
    Make a title strip embeddable.

    The strip is very wide and short; squashing it into a square distorts it, but
    the SAME distortion is applied to database and query strips so it cancels for
    matching.  Contrast is normalised because a name rendered in gold foil versus
    flat black otherwise dominates the embedding.
    """
    g = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
    g = cv2.resize(g, (size, size), interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def strip_sharpness(strip):
    """Laplacian variance of the strip, i.e. is there legible text detail here."""
    g = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def base_of(folder):
    p = folder.split("-")
    while p and p[-1].isdigit():
        p.pop()
    return "-".join(p).lower()


def load_index_vectors(index_path=None):
    """faiss must not share a process with torch/MPS, so export in a subprocess."""
    import json
    import subprocess
    index_path = index_path or os.path.join(REPO, "savedModels", "dino_index.faiss")
    cache = index_path + ".npy"
    if not (os.path.exists(cache)
            and os.path.getmtime(cache) >= os.path.getmtime(index_path)):
        subprocess.run(
            [sys.executable, "-c",
             "import sys, numpy as np, faiss;"
             "idx = faiss.read_index(sys.argv[1]);"
             "np.save(sys.argv[2], idx.reconstruct_n(0, idx.ntotal))",
             index_path, cache], check=True)
    meta = json.load(open(os.path.join(REPO, "savedModels", "dino_meta.json")))
    names = [m["card_name"] for m in meta]
    return (np.load(cache, mmap_mode="r"), names,
            np.array([base_of(n) for n in names]),
            [m["abs_path"] for m in meta])


def db_folders(card_db=None):
    card_db = card_db or os.path.join(REPO, "cardDatabaseFull")
    out = {}
    for f in os.listdir(card_db):
        d = os.path.join(card_db, f)
        if not os.path.isdir(d):
            continue
        imgs = [x for x in sorted(os.listdir(d))
                if x.lower().endswith((".jpg", ".jpeg", ".png"))]
        if imgs:
            out.setdefault(base_of(f), []).append(os.path.join(d, imgs[0]))
    return out


def load_eval(sets=("eval_video", "eval_real")):
    import json
    out = []
    for s in sets:
        mp = os.path.join(REPO, s, "manifest.json")
        if not os.path.exists(mp):
            continue
        for m in json.load(open(mp)):
            out.append((s, m["file"], os.path.join(REPO, s, "crops", m["file"]),
                        base_of(m["label"] + "-0-0")))
    return out
