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
from collections import Counter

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
            # Must be card-shaped AND cover most of the crop.  Without the area
            # test the strongest rectangle is often the INNER ARTWORK FRAME, and
            # warping that to fill the canvas crops the title off entirely — the
            # measured cause of OCR reading nothing on cards whose name is
            # plainly legible in the crop.
            if (hei > 1 and 0.55 < wid / hei < 0.90
                    and wid * hei >= 0.55 * frame_area):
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
            if (wid > 1 and hei > 1 and 0.45 < wid / hei < 1.0
                    and wid * hei >= 0.55 * frame_area):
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


def _contrast_variants(strip):
    """
    Contrast paths to try on a title strip.

    Card names are silver or gold foil on a coloured band, so the text differs
    from its background as much in SATURATION as in luminance.  Plain greyscale
    throws that away: on a real blurry Arcana Knight Joker crop, greyscale+CLAHE
    read nothing at all while V-S with an adaptive threshold read 'URANAWJORK' —
    garbled, but recognisably the right card.

    V-S is value minus saturation, i.e. "bright but washed out", which is what
    foil lettering looks like against a saturated border.
    """
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2].astype(np.int16)
    sat = hsv[:, :, 1].astype(np.int16)
    vs = cv2.normalize(v - sat, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # POLARITY MATTERS. The database scan of Arcana Knight Joker is the common
    # print: black serif on light purple. The physical card in real footage was a
    # foil print: silver text on dark purple. Tesseract expects dark-on-light, so
    # a foil name has to be inverted before it reads at all — adding the inverted
    # Otsu path took that card from ratio 0.519 to 0.710, which is the difference
    # between rank 24 and rank 1 against the whole database.
    grey = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)

    def prep(src):
        u = cv2.resize(src, None, fx=4.0, fy=4.0, interpolation=cv2.INTER_CUBIC)
        return cv2.createCLAHE(clipLimit=4.0, tileGridSize=(16, 4)).apply(u)

    grey_eq, vs_eq = prep(grey), prep(vs)
    return [
        grey_eq,                                              # dark-on-light print
        vs_eq,                                                # foil, equalised
        cv2.adaptiveThreshold(vs_eq, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                              cv2.THRESH_BINARY, 61, -8),     # foil, local threshold
        255 - cv2.threshold(vs_eq, 0, 255,
                            cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],  # inverted
    ]


def read_title_candidates(strip):
    """
    Every distinct decode of the strip, cheapest-first.

    No winner is chosen here.  Which contrast path works depends on the foil
    colour and how defocused the frame is, and picking by decode LENGTH was
    measurably wrong — it preferred long multi-line noise over short correct
    reads and took trusted identifications from 30/33 to 0/33.  Only the caller,
    which has the name list, can judge which decode looks like a real card name.
    """
    if not available():
        return []
    # psm 13 (raw line) is not redundant: dropping it cost 3 of 33
    # eval_real identifications. 6 (block) is what reads foil names.
    jobs = [(img, psm) for img in _contrast_variants(strip) for psm in ("7", "13", "6")]

    def decode(job):
        try:
            return _TESS.image_to_string(job[0], config=f"--psm {job[1]}").strip()
        except Exception:
            return ""

    # Each decode is a separate Tesseract process, so they run concurrently;
    # map() keeps the serial order, which the dedup below depends on.
    seen, out = set(), []
    for txt in _pool().map(decode, jobs):
        n = normalise(txt)
        if n and n not in seen:
            seen.add(n)
            out.append(txt)
    return out


_POOL = None


def _pool():
    global _POOL
    if _POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        _POOL = ThreadPoolExecutor(max_workers=12)
    return _POOL


def read_title(strip):
    """One best-effort decode, for callers that just want some text."""
    c = read_title_candidates(strip)
    return c[0] if c else ""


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


# A decode shorter than this cannot identify a card.  SequenceMatcher's ratio is
# length-normalised, so a 3-character decode like 'ree' scores 0.857 against the
# 4-character name 'REEX' with a healthy margin — two such false positives showed
# up on blurry video before this floor existed.  The shortest genuinely useful
# decodes measured were 'RAIGEKLA' (8) and 'URANAWJORK' (10).
MIN_DECODE_CHARS = 7

# Below this title-strip Laplacian variance there is no legible text, so the
# ~1s of Tesseract work is certain to be wasted.  Measured over 181 detections
# (labelled crops plus real video): every trusted identification came from a
# strip of sharpness >= 9.7, while unusable strips had median 4.2.  Cutting at
# 5.0 keeps headroom under that observed minimum and still skips ~46% of calls;
# the sweep in test/ocr-cost/ shows 8 would skip 59% but leaves only 1.7 of
# margin on 31 positive samples, which is not worth trading accuracy for.
MIN_STRIP_SHARPNESS = 5.0

# A new frame of an already-read card is only re-read when its title strip is
# this much sharper than the one the stored decodes came from.
PRIOR_RESHARPEN = 1.2

# match_database is a pure function of (name list, text) and costs ~100 ms, while
# video re-matches the same remembered decodes frame after frame.
_DB_MATCHES = {}


def match_database(ocr_text, all_names, min_ratio=0.80, min_margin=0.06):
    """
    Match OCR text against EVERY card name, not just the retrieval candidates.

    Top-K matching caps stage 2 at stage-1 recall: Arcana Knight Joker sits past
    rank 1000 on blurry crops, so even a perfect read had nothing to match
    against.  Searching all names removes that ceiling, and string comparison
    over ~14.5k names costs milliseconds.

    Accepting needs BOTH a decent absolute ratio and a clear win over the runner
    up, because a garbled read is not identifying information even though it
    scores something:

        read                    truth rank   ratio   margin   usable
        MONSTERREBORNREBOF          1        0.919   +0.080   yes
        RAIGEKLA                    1        0.800   +0.100   yes
        URANAWJORK                 24        0.519   +0.048   no

    Returns (best_name_key, ratio, margin, trusted).
    """
    from difflib import SequenceMatcher
    q = normalise(ocr_text)
    if len(q) < MIN_DECODE_CHARS or not all_names:
        return None, 0.0, 0.0, False

    # Scoring all ~14.5k names with SequenceMatcher costs ~0.4s per decode, which
    # is far too slow to run per detection. Two cheap prefilters cut the field to
    # a few hundred first, and neither can discard a name SequenceMatcher would
    # have rated highly: a ratio of `min_ratio` needs at least that fraction of
    # characters in common, which bounds both the length difference and the
    # character-set overlap.
    # The prefilters are derived from min_ratio, so a caller asking for an
    # unfiltered ranking (min_ratio=0) must not divide by it.
    # The bound has to cover the runner up, not just the winner: acceptance needs
    # margin >= min_margin, so a name scoring anywhere above best_r - min_margin
    # decides the outcome. Bounding at min_ratio dropped exactly that band, which
    # inflated the margin and opened the gate on ambiguous reads - "CRUCDEOFENDYPION"
    # hid ROGUEOFENDYMION at 0.774 behind CRUSADEROFENDYMION at 0.824 and reported
    # margin 0.357 instead of 0.049. Costs ~8% more per call.
    prefilter = max(0.30, min_ratio - min_margin)
    qc = Counter(q)
    lo = len(q) * prefilter / 2.0
    hi = len(q) * 2.0 / prefilter
    pool = []
    for n in all_names:
        k = n if n.isupper() and "-" not in n else card_name_key(n)
        if len(k) < 5 or not (lo <= len(k) <= hi):
            continue
        # ratio() is 2*M/T where M cannot exceed the multiset intersection, so this
        # is a true lower bound. Comparing *distinct*-character overlap against a
        # fraction of the distinct-character count is not, and dropped real matches
        # ("SKILLBEAIN" vs "SKILLDRAIN" scores exactly 0.800 but overlapped 6 < 6.4).
        if 2 * sum((qc & Counter(k)).values()) < prefilter * (len(q) + len(k)):
            continue
        pool.append(k)
    if not pool:
        return None, 0.0, 0.0, False

    # Cheap upper bound on the ratio, so full scoring only runs on plausible names
    sm = SequenceMatcher()
    sm.set_seq2(q)
    scored = []
    for k in pool:
        sm.set_seq1(k)
        bound = prefilter - 0.15
        if sm.real_quick_ratio() < bound or sm.quick_ratio() < bound:
            continue
        scored.append((sm.ratio(), k))
    if not scored:
        return None, 0.0, 0.0, False
    # Collapse to one entry per distinct card identity before measuring the
    # margin. A card with several art variants (Arcana Knight Joker has two)
    # appears in `pool` once per variant, all sharing a key and scoring
    # identically, so counting them as separate matches drives the runner-up
    # margin to 0.0 and voids an otherwise perfect read. The margin is meant to
    # reject ambiguity between *different* cards, not between prints of one.
    best_by_key = {}
    for r, k in scored:
        if r > best_by_key.get(k, -1.0):
            best_by_key[k] = r
    distinct = sorted(((r, k) for k, r in best_by_key.items()), reverse=True)
    best_r, best_n = distinct[0]
    second = distinct[1][0] if len(distinct) > 1 else 0.0
    margin = best_r - second
    return best_n, best_r, margin, (best_r >= min_ratio and margin >= min_margin)


def identify(crop_bgr, candidate_names, all_names=None, prior=None):
    """
    Full stage 2 on one crop.

    Several decodes are produced and the one that best matches a real card name
    wins — the name list acts as a language model over noisy OCR output.

    With `all_names`, the decode is additionally matched against the WHOLE
    database, which removes the stage-1 recall ceiling.

    Returns a dict:
      text        winning decode ('' if unreadable / unavailable)
      ratio       name-match ratio within candidate_names
      index       index into candidate_names of the best match (-1 if none)
      trusted     ratio >= OCR_TRUST_RATIO (safe to reorder candidates)
      db_name     best match over all_names, if supplied
      db_ratio    its ratio
      db_margin   its lead over the runner up
      db_trusted  ratio and margin both clear their thresholds
      rect        rectification method used
      sharpness   title-strip Laplacian variance of the strip the decodes came from
      decodes     the decodes used, for passing back as `prior`
      reused      True when `prior` decodes were used instead of reading this crop

    `prior` ({"decodes", "sharpness", "final"}) is an earlier read of the same
    physical card. It is reused unless it is not final and this crop's title
    strip is at least PRIOR_RESHARPEN times sharper, i.e. likely to read better.
    """
    if prior and prior["final"]:
        method, sharp = "prior", None
    else:
        card, method = rectify_card(crop_bgr)
        strip = title_strip(card)
        sharp = strip_sharpness(strip)
    reused = bool(prior) and (sharp is None or sharp < PRIOR_RESHARPEN * prior["sharpness"])

    if reused:
        decodes, sharp = prior["decodes"], prior["sharpness"]
    # A Laplacian variance is essentially free; Tesseract is not. If there is no
    # text detail in the strip, skip the ~1s of decoding that cannot succeed.
    elif sharp < MIN_STRIP_SHARPNESS:
        return {"text": "", "ratio": 0.0, "index": -1, "trusted": False,
                "rect": method, "sharpness": sharp, "skipped": True,
                "db_name": None, "db_ratio": 0.0, "db_margin": 0.0,
                "db_trusted": False, "decodes": [], "reused": False}
    else:
        # Decode once: this is 4 contrast variants x 3 segmentation modes, so
        # re-deriving it per matching pass would multiply the Tesseract calls.
        decodes = read_title_candidates(strip)

    best = {"text": decodes[0] if decodes else "", "ratio": 0.0, "index": -1}
    for text in decodes:
        # Same floor the database pass applies. Without it the case MIN_DECODE_CHARS was
        # written for is the one that slips through: 'REE' scores 0.857 against the card
        # REEX and 'DARK' 0.889 against DDARK, which sets trusted and opens the stage-3
        # display gate on noise. 176 card names are 6 characters or shorter.
        if len(normalise(text)) < MIN_DECODE_CHARS:
            continue
        idx, ratio, _ = match_candidates(text, candidate_names)
        if ratio > best["ratio"]:
            best = {"text": text, "ratio": ratio, "index": idx}

    out = {**best, "trusted": best["ratio"] >= OCR_TRUST_RATIO,
           "rect": method, "sharpness": sharp, "skipped": False,
           "db_name": None, "db_ratio": 0.0, "db_margin": 0.0,
           "db_trusted": False, "decodes": decodes, "reused": reused}

    # The whole-database pass only earns its cost when the candidate list did not
    # already settle it, and only for decodes long enough to identify anything.
    if all_names and not out["trusted"]:
        # Every qualifying decode is scored, NOT just the longest few: preferring
        # length is the same mistake that once zeroed out identification, because
        # long multi-line noise outranks the short correct read.
        # A list, not a set: the loop breaks on the first *trusted* decode, and set
        # iteration order follows per-process string hashing, so two runs of the same
        # frame could settle on different cards. read_title_candidates already
        # de-duplicates and returns the decodes cheapest-first.
        for text in [d for d in decodes if len(normalise(d)) >= MIN_DECODE_CHARS]:
            ck = (id(all_names), text)
            if ck not in _DB_MATCHES:
                if len(_DB_MATCHES) > 10000:
                    _DB_MATCHES.clear()
                _DB_MATCHES[ck] = match_database(text, all_names)
            nm, r, mg, tr = _DB_MATCHES[ck]
            # `tr or` because trusted is the decision, not the ratio: a trusted decode
            # scoring below an earlier ambiguous one never reached the break, so a correct
            # identification was dropped in favour of the read the margin test rejected.
            if tr or r > out["db_ratio"]:
                out.update(db_name=nm, db_ratio=r, db_margin=mg, db_trusted=tr)
                if tr:
                    out["text"] = text
                    break
    return out
