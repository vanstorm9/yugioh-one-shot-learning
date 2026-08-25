# -*- coding: utf-8 -*-
"""
Stage-2 card identification by reading the card name.

Why this exists: the whole card is resized to 224x224 before DINOv2 sees it, so
the ~602x83 name strip on an 813x1185 scan is squeezed to roughly 170x15 and the
text is destroyed.  Every stable confusion measured on this dataset is
art-identical but name-distinct — Kuriboh / Magikuriboh / Detonating Kuriboh,
Monster Reborn / Monster Reborn Reborn, Dark Magician / ...Magician of Black
Magic — so the name is exactly the discriminating signal we throw away.

Reading it back recovers that signal.  Two measured properties make this cheap:

  * OCR runs once per detection, not once per candidate; matching against the
    candidate list is plain string comparison.
  * The OCR does not need to be accurate in absolute terms.  Only 7/33 decodes
    were character-exact in testing, yet accuracy was 100%, because choosing
    among ~20 known candidates is far easier than open-ended reading.
    'RAIGEKL, a' is unambiguous once the candidate list is known.

See test/hybrid-title-rerank/ for the experiments behind every constant here.

Tesseract is optional: if it is missing, `available()` returns False and callers
fall back to stage-1 retrieval alone.
"""

import re

import numpy as np
import cv2

# --- canonical card geometry, as fractions of a rectified card ---------------
# The name line sits below the top border; the far right holds the attribute
# symbol.  0.84 was measured best: 0.79 clips the last glyph ("REBOF" for
# "REBORN"), while 0.88 drags in the symbol and adds noise characters.
TITLE_TOP, TITLE_BOT = 0.038, 0.108
TITLE_LEFT, TITLE_RIGHT = 0.050, 0.840

CARD_W, CARD_H = 813, 1185          # matches the database scans

# Name-match ratio above which the OCR pick is trusted.  Measured cliff: ratio
# >= 0.6 picked the right card 26/26 times, ratio < 0.5 only 2/26.  0.80 sits
# safely inside the reliable region.
OCR_TRUST_RATIO = 0.80

_TESS = None


def available():
    """True if Tesseract can be used. Result is cached."""
    global _TESS
    if _TESS is None:
        try:
            import pytesseract
            pytesseract.get_tesseract_version()
            _TESS = pytesseract
        except Exception:
            _TESS = False
    return _TESS is not False


def _order_corners(pts):
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.float32([pts[np.argmin(s)], pts[np.argmin(d)],
                       pts[np.argmax(s)], pts[np.argmax(d)]])


def rectify_card(bgr, out_w=CARD_W, out_h=CARD_H):
    """
    Warp the card inside `bgr` to a canonical upright rectangle.

    Necessary because a YOLO box is axis-aligned while the card inside it is
    usually rotated — a fixed fractional crop would slice the wrong pixels.

    Returns (rectified, method) where method is 'quad' (perspective corrected),
    'rotrect' (rotation corrected) or 'passthrough' (nothing card-like found).
    """
    h, w = bgr.shape[:2]
    gray = cv2.bilateralFilter(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 7, 60, 60)
    frame_area = h * w

    edges = cv2.dilate(cv2.Canny(gray, 30, 110), np.ones((3, 3), np.uint8), 1)
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:8]:
        if cv2.contourArea(c) < 0.25 * frame_area:
            break
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            src = _order_corners(approx.reshape(4, 2).astype(np.float32))
            wid = (np.linalg.norm(src[1] - src[0]) + np.linalg.norm(src[2] - src[3])) / 2
            hei = (np.linalg.norm(src[3] - src[0]) + np.linalg.norm(src[2] - src[1])) / 2
            if hei > 1 and 0.55 < wid / hei < 0.90:      # reject desk edges
                M = cv2.getPerspectiveTransform(
                    src, np.float32([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]]))
                return cv2.warpPerspective(bgr, M, (out_w, out_h)), "quad"

    thr = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    cnts, _ = cv2.findContours(thr, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(c) > 0.20 * frame_area:
            src = _order_corners(cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32))
            wid = np.linalg.norm(src[1] - src[0])
            hei = np.linalg.norm(src[3] - src[0])
            if wid > 1 and hei > 1 and 0.45 < wid / hei < 1.0:
                M = cv2.getPerspectiveTransform(
                    src, np.float32([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]]))
                return cv2.warpPerspective(bgr, M, (out_w, out_h)), "rotrect"

    return cv2.resize(bgr, (out_w, out_h)), "passthrough"


def title_strip(card_bgr):
    """Crop the name line from an already-rectified card."""
    h, w = card_bgr.shape[:2]
    return card_bgr[int(TITLE_TOP * h):int(TITLE_BOT * h),
                    int(TITLE_LEFT * w):int(TITLE_RIGHT * w)]


def strip_sharpness(strip):
    """Laplacian variance — near zero means there is no legible text here."""
    return float(cv2.Laplacian(cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY),
                               cv2.CV_64F).var())


def read_title(strip):
    """
    OCR a title strip. Returns '' if Tesseract is unavailable or reads nothing.

    Upscaled 2x because Tesseract wants roughly 30px glyph height, and contrast
    equalised so gold-foil names read like flat black ones.
    """
    if not available():
        return ""
    g = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
    for psm in ("7", "6"):                  # single line, then block
        try:
            txt = _TESS.image_to_string(g, config=f"--psm {psm}").strip()
        except Exception:
            txt = ""
        if normalise(txt):
            return txt
    return ""


def normalise(s):
    """Uppercase alphanumerics only — OCR punctuation and spacing are unreliable."""
    return re.sub(r"[^A-Z0-9]", "", s.upper())


def card_name_key(card_folder):
    """'Arcana-Knight-Joker-0-6150044' -> 'ARCANAKNIGHTJOKER'"""
    parts = card_folder.split("-")
    while parts and parts[-1].isdigit():
        parts.pop()
    return normalise(" ".join(parts))


def match_candidates(ocr_text, candidate_names):
    """
    Score OCR text against candidate card folder names.

    Returns (best_index, best_ratio, ratios).  best_index is -1 when there is no
    usable text.  Ratio is difflib's SequenceMatcher on normalised strings.
    """
    from difflib import SequenceMatcher
    q = normalise(ocr_text)
    if not q or not candidate_names:
        return -1, 0.0, []
    ratios = [SequenceMatcher(None, q, card_name_key(n)).ratio()
              for n in candidate_names]
    bi = int(np.argmax(ratios))
    return bi, float(ratios[bi]), ratios


def identify(crop_bgr, candidate_names):
    """
    Full stage 2 on one crop.

    Returns a dict:
      text        raw OCR output ('' if unreadable / unavailable)
      ratio       best name-match ratio over the candidates
      index       index into candidate_names of the best match (-1 if none)
      trusted     ratio >= OCR_TRUST_RATIO
      rect        rectification method used
      sharpness   title-strip Laplacian variance
    """
    card, method = rectify_card(crop_bgr)
    strip = title_strip(card)
    text = read_title(strip)
    idx, ratio, _ = match_candidates(text, candidate_names)
    return {"text": text, "ratio": ratio, "index": idx,
            "trusted": ratio >= OCR_TRUST_RATIO,
            "rect": method, "sharpness": strip_sharpness(strip)}
