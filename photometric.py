"""
Photometric normalisation for card crops before embedding.

Real captures differ from the clean gallery scans mostly in light, not shape:
stage-light colour casts, over-exposure, sleeve glare and holo foil sparkle.
Each step takes and returns a BGR uint8 image; `apply(img, "spec+gw+clahe")`
chains steps in order.

  gw       grey-world white balance: scale channels to a common mean
  stretch  per-channel 1st-99th percentile stretch (auto levels)
  clahe    contrast-limited histogram equalisation on LAB lightness
  msr      multi-scale Retinex, divides out smooth illumination
  spec     inpaint blown-out, desaturated pixels (glare, specular highlights)
  holo     edge-preserving smoothing that suppresses foil sparkle
  gamma    lift or lower midtones so the median lightness lands near 0.5
"""
import cv2
import numpy as np


def gw(img):
    f = img.astype(np.float32)
    f *= f.mean() / (f.reshape(-1, 3).mean(axis=0) + 1e-6)
    return np.clip(f, 0, 255).astype(np.uint8)


def stretch(img, lo=1, hi=99):
    out = np.empty_like(img)
    for c in range(3):
        a, b = np.percentile(img[..., c], (lo, hi))
        out[..., c] = np.clip((img[..., c].astype(np.float32) - a) * 255 / max(b - a, 1), 0, 255)
    return out


def clahe(img, clip=2.0, tiles=8):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def msr(img, sigmas=(15, 80, 250)):
    f = img.astype(np.float32) + 1.0
    scale = max(img.shape[:2]) / 600       # sigmas are tuned for ~600 px crops
    r = sum(np.log(f) - np.log(cv2.GaussianBlur(f, (0, 0), s * scale) + 1.0) for s in sigmas)
    r /= len(sigmas)
    out = np.empty_like(img)
    for c in range(3):
        a, b = np.percentile(r[..., c], (1, 99))
        out[..., c] = np.clip((r[..., c] - a) * 255 / max(b - a, 1e-6), 0, 255)
    return out


def spec(img, v_min=235, s_max=60):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = ((hsv[..., 2] >= v_min) & (hsv[..., 1] <= s_max)).astype(np.uint8) * 255
    if mask.mean() < 0.5:       # under ~0.2% of pixels: nothing to fix
        return img
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    radius = max(3, int(max(img.shape[:2]) / 100))
    return cv2.inpaint(img, mask, radius, cv2.INPAINT_TELEA)


def holo(img):
    d = max(5, int(max(img.shape[:2]) / 80) | 1)
    return cv2.bilateralFilter(img, d, 40, d)


def gamma(img):
    v = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    g = np.log(0.5) / np.log(np.clip(np.median(v), 0.05, 0.95))
    lut = np.clip(((np.arange(256) / 255.0) ** g) * 255, 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


STEPS = {"gw": gw, "stretch": stretch, "clahe": clahe, "msr": msr,
         "spec": spec, "holo": holo, "gamma": gamma}


def apply(img, chain):
    """chain: '' / 'none' for identity, else step names joined by '+'."""
    if not chain or chain == "none":
        return img
    for step in chain.split("+"):
        img = STEPS[step](img)
    return img
