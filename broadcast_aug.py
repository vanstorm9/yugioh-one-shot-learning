"""
Render an official card scan the way a tournament broadcast shows it: sleeved, slightly tilted,
lying on a playmat, ~60-190 px tall, under coloured stage light, blurred and video-compressed.

Backgrounds are real frames from the TRAINING split of the YouTube tournament clips only
(eval/heldout_all.txt videos are excluded), so no held-out pixels reach training.

Every magnitude is a named entry in `DEFAULTS`, so a render profile can be fitted against real
crops instead of hand-guessed — see `tune_broadcast_aug.py` and `PROFILES` below. Calling
`broadcast(scan)` with no profile reproduces the hand-tuned behaviour exactly.

  python broadcast_aug.py --build-pool          # sample background patches once
  python broadcast_aug.py --preview out.jpg     # render a grid to eyeball against real crops
  python broadcast_aug.py --preview out.jpg --profile webcam
"""
import argparse
import glob
import json
import os
import random

import cv2
import numpy as np

ROOT = os.path.expanduser("~/data/yt_tournament")
POOL = os.path.join(ROOT, "cache", "broadcast_bg.npy")
PROFILE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "aug_profiles")
_pool = None

# Largest crop any profile may render, long side in px. A fitted profile sets both the card
# height and four independent pads, and their product is unbounded: a search exploring the
# top of those ranges asked for 2501x1453 crops at 565 ms each, which is ~50x the cost of a
# typical render and enough transient float32 to get the process reaped on a loaded machine.
# Well above the real p95 card height, and above anything DEFAULTS can produce, so capping
# here costs nothing and makes the renderer safe to hand an arbitrary parameter vector.
MAX_CROP_SIDE = 1300

# ---------------------------------------------------------------------------
# Tunable render parameters
# ---------------------------------------------------------------------------
# `<name>_lo`/`<name>_hi` bound a uniform draw; `<name>_p` is a probability. Values here are
# the hand-tuned originals, so DEFAULTS alone reproduces the behaviour this file shipped with.
DEFAULTS = {
    # Sleeve: a thin coloured border with a slight sheen.
    "sleeve_t_lo": 0.015, "sleeve_t_hi": 0.05,
    "sleeve_dark_p": 0.5, "sleeve_dark_lo": 0.05, "sleeve_dark_hi": 0.35,

    # Size on screen and the padding the detector box leaves around the card.
    "card_h_lo": 80, "card_h_hi": 200,
    "pad_lo": 0.04, "pad_hi": 0.14,
    "jitter": 0.06,

    # Per-side padding deviation. With one symmetric pad the rendered crop always has the
    # scan's own aspect ratio (1.436, sd 0.010), while real rectified OBB crops run
    # 1.366 sd 0.137 because the detector box is loose on one axis, off-centre, or cutting
    # into the card. That near-constant aspect is a single feature a classifier can split on
    # to identify a render regardless of how well everything else matches, so the deviation
    # has to be modelled. pad_aniso 0 keeps the old symmetric single-draw behaviour.
    "pad_aniso": 0.0, "pad_jit_lo": -0.12, "pad_jit_hi": 0.12,
    # Extra padding on the vertical axis only. pad_aniso jitters all four sides from one
    # distribution, so it widens the aspect spread but leaves its mean at the scan's own
    # 1.457 — and real crops sit at 1.366 on the webcam and 1.583 on the duel capture,
    # because each camera's detector boxes are systematically looser on one axis. Matching a
    # mean needs a deterministic shift, not a wider draw.
    "pad_y_delta": 0.0,

    # A neighbouring card overlapping one side, as in fanned or stacked zones.
    "neighbour_p": 0.3, "neighbour_f_lo": 0.08, "neighbour_f_hi": 0.35,

    # Stage light: per-channel gain, gamma, washed-out contrast, desaturation, tint, haze.
    "gain_lo": 0.6, "gain_hi": 1.4,
    # Standing white-balance offset on blue and red. The three channel gains are drawn from
    # one range, so the expected cast is exactly neutral however wide that range is, while
    # every real capture sits off-neutral (log B/G is +0.07 on the webcam, +0.15 on
    # broadcast). Same reason pad_y_delta exists: a mean needs a shift, not a wider draw.
    "gain_b_mul": 1.0, "gain_r_mul": 1.0,
    "gamma_lo": 0.7, "gamma_hi": 1.4,
    "contrast_lo": 0.55, "contrast_hi": 1.0,
    "bright_lo": -25, "bright_hi": 25,
    "sat_lo": 0.3, "sat_hi": 1.0,
    "tint_p": 0.3, "tint_gain_lo": 0.5, "tint_gain_hi": 1.3,
    "tint_lum_lo": 0.8, "tint_lum_hi": 1.1, "tint_chroma_lo": 0.0, "tint_chroma_hi": 0.3,
    "haze_mul_lo": 0.7, "haze_mul_hi": 1.0,
    "haze_add_lo": 0.0, "haze_add_hi": 50.0, "haze_chan_lo": 0.3, "haze_chan_hi": 1.0,
    "glow_p": 0.3, "glow_amp_lo": 40, "glow_amp_hi": 140,

    # Optics and transmission.
    "blur_p": 0.7, "blur_sigma_lo": 0.3, "blur_sigma_hi": 1.3,
    "mblur_p": 0.2, "mblur_k_max": 7,
    "noise_lo": 0.0, "noise_hi": 6.0,
    "jpeg_q_lo": 12, "jpeg_q_hi": 60,

    # Grain and sharpening. Everything above can only remove detail — blur, desaturate,
    # compress — but a real crop has detail a clean 1185 px scan does not: print rosettes,
    # paper and sleeve texture, sensor grain, and the sharpening every webcam ISP applies
    # before encoding. Without these the renders stay measurably smoother than real crops
    # however the blur and JPEG terms are set. Off by default, so DEFAULTS is unchanged.
    "grain_p": 0.0, "grain_amp_lo": 0.0, "grain_amp_hi": 0.0,
    "grain_coarse_lo": 0.0, "grain_coarse_hi": 1.0,
    "sharpen_p": 0.0, "sharpen_amp_lo": 0.0, "sharpen_amp_hi": 0.0,
    "sharpen_sigma_lo": 0.5, "sharpen_sigma_hi": 2.0,

    # Overhead-webcam defects (defects=True only).
    "washout_p": 0.2, "washout_a_lo": 0.4, "washout_a_hi": 0.85,
    "washout_v_lo": 225, "washout_v_hi": 255,
    "toploader_p": 0.3, "rim_t_lo": 0.03, "rim_t_hi": 0.08,
    "rim_amp_lo": 20, "rim_amp_hi": 60,
    "band_w_lo": 0.05, "band_w_hi": 0.25, "band_blur_lo": 0.5, "band_blur_hi": 2.0,
    "band_amp_lo": 35, "band_amp_hi": 110,
    "hand_p": 0.15,
    "streak_p": 0.35, "streak_frac_lo": 0.02, "streak_frac_hi": 0.25,
    "trunc_p": 0.15, "trunc_f_lo": 0.15, "trunc_f_hi": 0.5,
}


def _u(P, key):
    """Uniform draw from `<key>_lo`..`<key>_hi`, tolerant of a search that inverts them."""
    lo, hi = P[key + "_lo"], P[key + "_hi"]
    return random.uniform(min(lo, hi), max(lo, hi))


def load_profile(name):
    """Read a fitted profile; returns DEFAULTS merged with it. `name` may be a path."""
    if name in (None, "", "default"):
        return dict(DEFAULTS)
    path = name if os.path.isfile(name) else os.path.join(PROFILE_DIR, f"{name}.json")
    with open(path) as fh:
        return {**DEFAULTS, **json.load(fh)["params"]}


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


def _grain(h, w, coarse):
    """Unit-variance grain, mixed between per-pixel and a 4x-upsampled coarse component.

    White noise is nearly gone once a 700 px crop is resized to the 224 px the model reads —
    averaging 3x3 pixels divides it by three. Real paper and sensor texture is correlated over
    several pixels and survives that resize, which is why `coarse` is worth a parameter.
    """
    fine = np.random.standard_normal((h, w)).astype(np.float32)
    if coarse <= 0:
        return fine
    small = np.random.standard_normal((max(h // 4, 1), max(w // 4, 1))).astype(np.float32)
    up = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    # Upsampling shrinks the variance; rescale so `coarse` mixes equal-power components.
    up *= 1.0 / (up.std() + 1e-6)
    return fine * (1 - coarse) + up * coarse


def _soft_blur(mask, sigma):
    """Gaussian blur of a smooth single-channel mask, cheap at large sigma.

    A webcam card fills ~700 px, and the glow mask's sigma scales with crop width, so the
    direct kernel reaches ~1000 px across and costs the better part of a second. The mask has
    no detail to lose at that scale, so blurring a downsampled copy is visually equivalent
    and roughly two orders of magnitude faster.

    The threshold sits above the largest sigma a DEFAULTS render can reach, so the shipped
    profile still goes down the exact path it always did.
    """
    if sigma <= 40:
        return cv2.GaussianBlur(mask, (0, 0), sigma)
    f = min(8, max(2, int(sigma / 8)))
    h, w = mask.shape[:2]
    sh, sw = max(1, h // f), max(1, w // f)
    small = cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / f)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def set_bg_subset(n, seed=0):
    """Hold only n background patches in RAM.

    The pool on disk is ~1.2 GB and `_bg` indexes it at random, so a long render loop walks
    the whole file through the page cache. A tuner doing tens of thousands of renders wants a
    fixed working set instead.
    """
    global _pool
    full = np.load(POOL, mmap_mode="r")
    idx = np.random.default_rng(seed).choice(len(full), min(n, len(full)), replace=False)
    _pool = np.array(full[np.sort(idx)])


def _bg():
    global _pool
    if _pool is None:
        _pool = np.load(POOL, mmap_mode="r")
    return np.array(_pool[random.randrange(len(_pool))])


def _webcam_defects(img, H, P):
    """Overhead-webcam failures on a float32 crop whose card is H px tall.

    Magnitudes come from recordings/live_20261208_000505: camera pans move 20-60 px per frame
    on a ~250 px card, top-loaders throw sharp specular bands or wash the whole card toward
    white (the commonest buried miss), hands cross cards being placed.
    """
    ch, cw = img.shape[:2]
    if random.random() < P["washout_p"]:
        # Whole-card washout: overexposed top-loader reflection, faint art left.
        a = _u(P, "washout_a")
        img[:] = img * (1 - a) + _u(P, "washout_v") * a
    if random.random() < P["toploader_p"]:
        # Top-loader: a clear, lighter rim and one or two hard-edged specular bands.
        t = max(2, int(min(cw, ch) * _u(P, "rim_t")))
        rim = np.zeros((ch, cw), np.float32)
        cv2.rectangle(rim, (0, 0), (cw - 1, ch - 1), 1.0, t)
        img += rim[..., None] * _u(P, "rim_amp")
        for _ in range(random.randint(1, 2)):
            band = np.zeros((ch, cw), np.float32)
            a, w = np.radians(random.uniform(0, 180)), _u(P, "band_w") * max(cw, ch)
            c = np.float32([random.uniform(0, cw), random.uniform(0, ch)])
            d, n = np.float32([np.cos(a), np.sin(a)]) * 2 * max(cw, ch), np.float32([-np.sin(a), np.cos(a)]) * w / 2
            cv2.fillConvexPoly(band, np.int32([c - d - n, c + d - n, c + d + n, c - d + n]), 1.0)
            band = cv2.GaussianBlur(band, (0, 0), _u(P, "band_blur"))
            img += band[..., None] * _u(P, "band_amp")
    if random.random() < P["hand_p"]:
        # A hand reaching in from one edge: skin-toned, soft-edged.
        m = np.zeros((ch, cw), np.float32)
        side = random.choice("lrtb")
        cx = {"l": 0, "r": cw, "t": random.uniform(0, cw), "b": random.uniform(0, cw)}[side]
        cy = {"t": 0, "b": ch, "l": random.uniform(0, ch), "r": random.uniform(0, ch)}[side]
        ax, ay = int(cw * random.uniform(0.15, 0.4)), int(ch * random.uniform(0.15, 0.4))
        cv2.ellipse(m, (int(cx), int(cy)), (ax, ay), random.uniform(0, 180), 0, 360, 1.0, -1)
        m = _soft_blur(m, max(1.0, cw / 30))[..., None]
        skin = np.float32([random.uniform(120, 190), random.uniform(140, 205), random.uniform(180, 240)])
        img[:] = img * (1 - m) + skin * random.uniform(0.6, 1.1) * m
    if random.random() < P["streak_p"]:
        # Long motion streak, as a fraction of card height (pan p90 ~0.08, pans up to ~0.25).
        lo, hi = min(P["streak_frac_lo"], P["streak_frac_hi"]), max(P["streak_frac_lo"], P["streak_frac_hi"])
        k = int(H * np.exp(random.uniform(np.log(max(lo, 1e-4)), np.log(max(hi, 1e-4))))) | 1
        if k >= 3:
            K = np.zeros((k, k), np.float32)
            K[k // 2] = 1 / k
            K = cv2.warpAffine(K, cv2.getRotationMatrix2D((k // 2, k // 2), random.uniform(0, 180), 1), (k, k))
            img[:] = cv2.filter2D(img, -1, K)
    if random.random() < P["trunc_p"]:
        # Card cut by the frame edge: the detector boxes only the visible part.
        f, side = _u(P, "trunc_f"), random.choice("lrtb")
        sl = {"l": np.s_[:, int(cw * f):], "r": np.s_[:, :cw - int(cw * f)],
              "t": np.s_[int(ch * f):, :], "b": np.s_[:ch - int(ch * f), :]}[side]
        img = cv2.resize(img[sl], (cw, ch))
    return img


def broadcast(scan_bgr, defects=False, cfg=None):
    """BGR scan -> BGR crop that looks like a padded detector crop from a broadcast frame.

    defects=True adds overhead-webcam failures (top-loader glare, hands, long motion blur,
    truncation); validation renders leave it off so scores stay comparable across rounds.
    cfg is a partial override of DEFAULTS, e.g. from `load_profile("webcam")`.
    """
    P = DEFAULTS if cfg is None else {**DEFAULTS, **cfg}
    card = scan_bgr
    h0, w0 = card.shape[:2]

    # Sleeve: a thin coloured border with a slight sheen.
    t = max(2, int(w0 * _u(P, "sleeve_t")))
    col = np.array([random.randint(0, 255) for _ in range(3)], np.uint8)
    if random.random() < P["sleeve_dark_p"]:
        col = (col * _u(P, "sleeve_dark")).astype(np.uint8)
    card = cv2.copyMakeBorder(card, t, t, t, t, cv2.BORDER_CONSTANT, value=col.tolist())

    # Size on screen, then a small perspective tilt.
    H = random.randint(int(min(P["card_h_lo"], P["card_h_hi"])), int(max(P["card_h_lo"], P["card_h_hi"])))
    W = max(8, int(round(H * card.shape[1] / card.shape[0])))
    card = cv2.resize(card, (W, H), interpolation=cv2.INTER_AREA)
    pad = _u(P, "pad")
    pad_y = pad + P["pad_y_delta"]
    if P["pad_aniso"] <= 0 and P["pad_y_delta"] == 0:
        # The exact original geometry, integer-rounded centring included: a general formula
        # rounds differently and shifts the warp sub-pixel.
        cw, ch = int(W * (1 + 2 * pad)), int(H * (1 + 2 * pad))
        ox, oy = (cw - W) / 2, (ch - H) / 2
    else:
        a = P["pad_aniso"]
        if a > 0:
            pl, pr = (max(pad + a * _u(P, "pad_jit"), -0.45) for _ in range(2))
            pt, pb = (max(pad_y + a * _u(P, "pad_jit"), -0.45) for _ in range(2))
        else:
            pl = pr = max(pad, -0.45)
            pt = pb = max(pad_y, -0.45)
        cw, ch = max(8, int(W * (1 + pl + pr))), max(8, int(H * (1 + pt + pb)))
        ox, oy = W * pl, H * pt
    if max(cw, ch) > MAX_CROP_SIDE:
        # Scale the whole composition, card included, so framing and aspect survive.
        # Unreachable under DEFAULTS (256 px at most), so this changes no shipped behaviour.
        f = MAX_CROP_SIDE / max(cw, ch)
        cw, ch = max(8, int(cw * f)), max(8, int(ch * f))
        ox, oy = ox * f, oy * f
        W, H = max(8, int(W * f)), max(8, int(H * f))
        card = cv2.resize(card, (W, H), interpolation=cv2.INTER_AREA)
    j = P["jitter"]
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    dst = np.float32([[x + ox + random.uniform(-j, j) * W, y + oy + random.uniform(-j, j) * H] for x, y in src])
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(card, M, (cw, ch), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full((H, W), 255, np.uint8), M, (cw, ch))
    bg = cv2.resize(_bg(), (cw, ch), interpolation=cv2.INTER_AREA)
    m = (mask.astype(np.float32) / 255)[..., None]
    img = warped.astype(np.float32) * m + bg.astype(np.float32) * (1 - m)
    if random.random() < P["neighbour_p"]:
        # A neighbouring card overlapping one side, as in fanned or stacked zones.
        side, f = random.choice("lrtb"), _u(P, "neighbour_f")
        other = cv2.resize(_bg(), (cw, ch))
        sl = {"l": np.s_[:, :int(cw * f)], "r": np.s_[:, cw - int(cw * f):],
              "t": np.s_[:int(ch * f), :], "b": np.s_[ch - int(ch * f):, :]}[side]
        img[sl] = other[sl]

    # Stage light: per-channel gain (white balance), gamma, washed-out contrast, tint.
    # BGR order; the draws stay in B, G, R sequence so the default stream is unchanged.
    img *= np.array([_u(P, "gain") * P["gain_b_mul"], _u(P, "gain"),
                     _u(P, "gain") * P["gain_r_mul"]], np.float32)
    img = 255 * (np.clip(img, 0, 255) / 255) ** _u(P, "gamma")
    c = _u(P, "contrast")
    img = (img - img.mean()) * c + img.mean() + _u(P, "bright")
    gray = img.mean(axis=2, keepdims=True)
    img = gray + (img - gray) * _u(P, "sat")
    if random.random() < P["tint_p"]:
        # Single-hue stage wash (purple/blue/red mats): luminance survives, chroma mostly doesn't.
        tint = np.array([_u(P, "tint_gain") for _ in range(3)], np.float32)
        img = gray * tint * _u(P, "tint_lum") + (img - gray) * _u(P, "tint_chroma")
    img = img * _u(P, "haze_mul") + _u(P, "haze_add") * np.array(
        [_u(P, "haze_chan") for _ in range(3)], np.float32)
    if random.random() < P["glow_p"]:
        g = np.zeros(img.shape[:2], np.float32)
        cv2.ellipse(g, (random.randrange(cw), random.randrange(ch)),
                    (random.randint(cw // 6, cw // 2), random.randint(ch // 6, ch // 2)),
                    random.randint(0, 180), 0, 360, 1.0, -1)
        g = _soft_blur(g, max(1.0, cw / 8))
        img += g[..., None] * _u(P, "glow_amp")
    if defects:
        img = _webcam_defects(img, H, P)
    img = np.clip(img, 0, 255).astype(np.uint8)

    # Optics and transmission: blur, sensor noise, heavy compression.
    if random.random() < P["blur_p"]:
        img = cv2.GaussianBlur(img, (0, 0), max(_u(P, "blur_sigma"), 1e-3))
    if random.random() < P["mblur_p"]:
        k = random.choice([k for k in (3, 5, 7) if k <= P["mblur_k_max"]] or [3])
        K = np.zeros((k, k), np.float32)
        K[k // 2] = 1 / k
        K = cv2.warpAffine(K, cv2.getRotationMatrix2D((k // 2, k // 2), random.uniform(0, 180), 1), (k, k))
        img = cv2.filter2D(img, -1, K)
    # The `> 0` guards short-circuit before random() is called, so a profile that leaves
    # grain and sharpening off consumes no draws and renders exactly as DEFAULTS always did.
    if P["grain_p"] > 0 and random.random() < P["grain_p"]:
        g = _grain(img.shape[0], img.shape[1], _u(P, "grain_coarse"))
        img = np.clip(img.astype(np.float32) + g[..., None] * _u(P, "grain_amp"),
                      0, 255).astype(np.uint8)
    if P["sharpen_p"] > 0 and random.random() < P["sharpen_p"]:
        f = img.astype(np.float32)
        img = np.clip(f + _u(P, "sharpen_amp") * (f - cv2.GaussianBlur(f, (0, 0),
                      max(_u(P, "sharpen_sigma"), 0.1))), 0, 255).astype(np.uint8)
    img = np.clip(img.astype(np.float32) + np.random.normal(0, max(_u(P, "noise"), 0), img.shape),
                  0, 255).astype(np.uint8)
    q = random.randint(int(min(P["jpeg_q_lo"], P["jpeg_q_hi"])), int(max(P["jpeg_q_lo"], P["jpeg_q_hi"])))
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-pool", action="store_true")
    ap.add_argument("--preview")
    ap.add_argument("--profile", default=None, help="fitted profile name or path")
    ap.add_argument("--defects", action="store_true")
    a = ap.parse_args()
    if a.build_pool:
        build_pool()
    if a.preview:
        cfg = load_profile(a.profile) if a.profile else None
        scans = random.Random(1).sample(glob.glob("./cardDatabaseFull/*/*.jpg"), 16)
        tiles = [cv2.resize(broadcast(cv2.imread(p), defects=a.defects, cfg=cfg), (112, 146))
                 for p in scans]
        cv2.imwrite(a.preview, np.vstack([np.hstack(tiles[i:i + 8]) for i in (0, 8)]))
