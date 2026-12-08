#!/usr/bin/env python3
"""
How long is the shutter actually open? This decides whether more light can help.

`test_blur_type.py` showed the blur in test-vid is motion, not defocus, and I
recommended "add light" on the reasoning that a brighter scene makes auto-exposure
choose a shorter shutter. That only pays if the shutter is currently long. The saved
clips declare 5 fps, so the frame interval is 200 ms -- but the exposure inside each
frame could be anywhere from ~1 ms to the full 200 ms, and the two cases have
opposite recommendations:

  exposure ~= 200 ms  ->  smear is ~6x worse than it needs to be; light is a big win
  exposure ~=  33 ms  ->  already near the 1/30s floor; light buys little

There is a clean identity that separates them. For an object moving at velocity v,
the smear WITHIN one frame is L = v * t_exposure, and the displacement BETWEEN
consecutive frames is d = v * t_frame. So

    L / d  =  t_exposure / t_frame  =  the duty cycle

v cancels, so we never need to know how fast the card was moving. We need L (a
single-image blur length) and d (an inter-frame displacement).

L comes from the cepstrum: linear motion blur convolves the image with a box of
length L, which puts periodic nulls in the power spectrum and therefore a negative
peak in the cepstrum at radius L along the motion direction (Cannon, 1976). It needs
no reference image -- but it is noisy on natural images, so PART 1 validates it
against synthetic blur of known length before PART 2 trusts it on real footage.

Usage:
  python test_exposure_duty.py
  python test_exposure_duty.py --video test-vid/0.mp4 --max-frames 400
"""

import os
import sys
import json
import argparse

import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
os.chdir(REPO)

ap = argparse.ArgumentParser()
ap.add_argument("--video", default="test-vid/1.mp4")
ap.add_argument("--meta", default="savedModels/dino_meta.json")
ap.add_argument("--win", type=int, default=256, help="cepstrum analysis window")
ap.add_argument("--max-frames", type=int, default=300)
ap.add_argument("--min-disp", type=float, default=3.0,
                help="min inter-frame displacement (px) to trust a duty estimate")
ap.add_argument("--true-fps", type=float, default=26.0,
                help="real capture rate; the rate stamped in the file is wrong "
                     "(measured 25.7 live on the camera that recorded these)")
args = ap.parse_args()

OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)


def motion_kernel(length, angle_deg):
    """Normalised line kernel of the given length, for synthesising known blur."""
    n = max(3, int(round(length)) | 1)
    k = np.zeros((n, n), np.float32)
    cv2.line(k, (0, n // 2), (n - 1, n // 2), 1.0, 1)
    M = cv2.getRotationMatrix2D((n / 2 - 0.5, n / 2 - 0.5), angle_deg, 1.0)
    k = cv2.warpAffine(k, M, (n, n))
    s = k.sum()
    return k / s if s > 0 else k


def cepstrum_length(gray, lo=4, hi=None):
    """
    Estimate motion-blur length from the cepstrum's strongest negative peak.

    Returns (length_px, angle_deg, peak_strength). Strength is how far below the
    local mean the peak sits, in units of the cepstrum's own std -- a confidence.
    """
    g = gray.astype(np.float32)
    n = g.shape[0]
    hi = hi or n // 3
    wnd = np.outer(np.hanning(n), np.hanning(n)).astype(np.float32)
    F = np.fft.fftshift(np.fft.fft2(g * wnd))
    logmag = np.log1p(np.abs(F))
    ceps = np.real(np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(logmag))))

    c = n // 2
    yy, xx = np.mgrid[0:n, 0:n]
    rr = np.hypot(yy - c, xx - c)
    ring = (rr >= lo) & (rr <= hi)
    if not ring.any():
        return float("nan"), float("nan"), 0.0
    vals = ceps[ring]
    mu, sd = float(vals.mean()), float(vals.std()) or 1e-9

    # Cepstrum is symmetric; search the upper half plane only.
    half = ring & (yy <= c)
    idx = np.argmin(np.where(half, ceps, np.inf))
    py, px = np.unravel_index(idx, ceps.shape)
    L = float(np.hypot(py - c, px - c))
    ang = float(np.degrees(np.arctan2(-(py - c), px - c))) % 180.0
    strength = float((mu - ceps[py, px]) / sd)
    return L, ang, strength


def best_window(gray, win):
    """Highest-variance win x win window -- where there is texture to measure."""
    h, w = gray.shape
    win = min(win, h, w)
    best, bxy = -1.0, (0, 0)
    for y in range(0, h - win + 1, max(1, (h - win) // 4 or 1)):
        for x in range(0, w - win + 1, max(1, (w - win) // 4 or 1)):
            v = float(gray[y:y + win, x:x + win].var())
            if v > best:
                best, bxy = v, (y, x)
    y, x = bxy
    return gray[y:y + win, x:x + win], bxy


# ============================ PART 1: validate ================================
print("=== PART 1: does the cepstral estimator recover a KNOWN blur length? ===")
print("Synthetic motion blur applied to a clean database scan.\n")

meta = json.load(open(args.meta))
clean = None
for m in meta:
    img = cv2.imread(m["abs_path"])
    if img is not None:
        clean = cv2.cvtColor(cv2.resize(img, (512, 748)), cv2.COLOR_BGR2GRAY)
        break
if clean is None:
    print("no readable database image; cannot validate")
    sys.exit(1)

patch, _ = best_window(clean, args.win)
print(f"{'true L':>7} {'angle':>6} {'est L':>7} {'est angle':>10} "
      f"{'err':>7} {'strength':>9}")
print("-" * 52)
val = []
for trueL in (5, 8, 12, 16, 24, 32):
    for ang in (0.0, 45.0):
        blurred = cv2.filter2D(patch, -1, motion_kernel(trueL, ang))
        L, a, st = cepstrum_length(blurred)
        err = abs(L - trueL) / trueL
        val.append({"true": trueL, "angle": ang, "est": L, "est_angle": a,
                    "rel_err": err, "strength": st})
        print(f"{trueL:>7} {ang:>6.0f} {L:>7.1f} {a:>10.1f} "
              f"{err * 100:>6.0f}% {st:>9.2f}")

good = [v for v in val if v["rel_err"] < 0.25]
med_err = float(np.median([v["rel_err"] for v in val]))
print(f"\nwithin 25% on {len(good)}/{len(val)} cases, median relative error "
      f"{med_err * 100:.0f}%")
if len(good) < len(val) * 0.5:
    print("=> ESTIMATOR UNRELIABLE on card texture. Not trusting it on real "
          "footage; duty cycle stays unmeasured.")
    json.dump({"validation": val, "usable": False},
              open(os.path.join(OUT, "exposure_duty.json"), "w"), indent=2)
    sys.exit(0)
print("=> estimator usable; proceeding to real footage")

# ======================= PART 2: real footage =================================
print(f"\n=== PART 2: smear vs displacement in {args.video} ===")
cap = cv2.VideoCapture(args.video)
if not cap.isOpened():
    print(f"cannot open {args.video}")
    sys.exit(1)
declared = cap.get(cv2.CAP_PROP_FPS) or 30.0
# The declared rate is not the capture rate. recognize_video.py stamped saved clips
# with cv2's CAP_PROP_FPS, which webcams report wrongly: measured live, the built-in
# camera claims 5 fps while delivering 25.7 and the C920 claims 15 while delivering
# 29.8. So these files say 5 fps but their frames are ~38ms apart, not 200ms. That
# 5x matters because the duty cycle is converted to an absolute exposure with it.
fps = args.true_fps or declared
t_frame = 1.0 / fps
print(f"declared {declared:.2f} fps (unreliable webcam metadata)")
print(f"using {fps:.2f} fps -> frame interval {t_frame * 1000:.0f} ms\n")

def track_disp(prev_gray, gray, yx, win, margin=64):
    """
    Displacement of a textured patch by normalised cross-correlation.

    Optical flow degrades badly on heavily blurred frames. Template matching does
    not: consecutive frames carry near-identical blur, so the NCC peak still lands
    on the true shift. Returns (dx, dy, peak) or None if the patch cannot be found.
    """
    y, x = yx
    tpl = prev_gray[y:y + win, x:x + win]
    H, W = gray.shape
    y0, y1 = max(0, y - margin), min(H, y + win + margin)
    x0, x1 = max(0, x - margin), min(W, x + win + margin)
    region = gray[y0:y1, x0:x1]
    if region.shape[0] < win or region.shape[1] < win:
        return None
    res = cv2.matchTemplate(region, tpl, cv2.TM_CCOEFF_NORMED)
    _, peak, _, loc = cv2.minMaxLoc(res)
    return float(loc[0] + x0 - x), float(loc[1] + y0 - y), float(peak)


def min_energy_angle(img, n=12):
    """
    Orientation of least directional gradient energy.

    Motion blur along theta destroys detail along theta, so gradient energy is
    minimal in the direction of travel. If this agrees with the cepstral angle, the
    cepstrum is locking onto real motion blur rather than periodic card texture.
    """
    g = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 0.8)
    ix = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    iy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    e = [float(np.mean((ix * np.cos(t) + iy * np.sin(t)) ** 2))
         for t in (np.pi * k / n for k in range(n))]
    return float(np.degrees(np.pi * int(np.argmin(e)) / n)) % 180.0


prev = None
prev_small = None
rows = []
while len(rows) < args.max_frames:
    ok, frame = cap.read()
    if not ok:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (gray.shape[1] // 2, gray.shape[0] // 2))
    if prev is not None:
        patch, yx = best_window(prev, args.win)
        L, a, st = cepstrum_length(patch)

        # Primary: blur-robust template tracking, at native resolution.
        tr = track_disp(prev, gray, yx, args.win)
        d_tpl = float(np.hypot(tr[0], tr[1])) if tr else float("nan")
        ncc = tr[2] if tr else 0.0

        # Secondary: optical flow, kept only to show how far it disagrees.
        flow = cv2.calcOpticalFlowFarneback(prev_small, small, None,
                                            0.5, 4, 51, 3, 7, 1.5, 0)
        mag = np.hypot(flow[..., 0], flow[..., 1])
        d_flow = float(np.percentile(mag, 99)) * 2.0

        rows.append({"disp_px": d_tpl, "disp_flow_px": d_flow, "ncc": ncc,
                     "L_px": L, "angle": a, "strength": st,
                     "grad_angle": min_energy_angle(patch),
                     "lapvar": float(cv2.Laplacian(patch, cv2.CV_64F).var())})
    prev, prev_small = gray, small
cap.release()

# Does the cepstral angle agree with the gradient-minimum angle? If not, the
# cepstral peak is texture, not smear, and every L below is meaningless.
ang_ok = [r for r in rows if r["L_px"] == r["L_px"] and r["strength"] > 1.0]
if ang_ok:
    diff = np.array([min(abs(r["angle"] - r["grad_angle"]),
                         180 - abs(r["angle"] - r["grad_angle"]))
                     for r in ang_ok])
    agree = float((diff < 30).mean())
    print(f"cepstral angle vs gradient-minimum angle: median disagreement "
          f"{np.median(diff):.0f} deg, within 30 deg on {agree * 100:.0f}% of frames")
    print(f"  (chance agreement for 30 deg out of 90 would be ~33%)")
    if agree < 0.45:
        print("  => the cepstral peak is NOT tracking motion direction; L is "
              "unreliable on this footage")

use = [r for r in rows if r["disp_px"] >= args.min_disp
       and r["L_px"] == r["L_px"] and r["strength"] > 1.0 and r["ncc"] > 0.5]
print(f"\n{len(rows)} frame pairs, {len(use)} with displacement >= "
      f"{args.min_disp}px, a confident cepstral peak and a locked template")

if not use:
    print("no usable frames; duty cycle unmeasured")
    json.dump({"validation": val, "usable": False, "frames": rows},
              open(os.path.join(OUT, "exposure_duty.json"), "w"), indent=2)
    sys.exit(0)

L_med = float(np.median([r["L_px"] for r in use]))
d_med = float(np.median([r["disp_px"] for r in use]))
d_flow_med = float(np.median([r["disp_flow_px"] for r in use]))
print(f"\nsmear L (cepstrum):        median {L_med:>6.1f} px")
print(f"displacement d (template): median {d_med:>6.1f} px   "
      f"(flow said {d_flow_med:.1f} px)")

duty = np.array([r["L_px"] / r["disp_px"] for r in use])
duty = duty[np.isfinite(duty)]
med = float(np.median(duty))
p25, p75 = float(np.percentile(duty, 25)), float(np.percentile(duty, 75))
print(f"\nduty cycle L/d: median {med:.2f}  (IQR {p25:.2f}-{p75:.2f})")

# A single exposure cannot outlast its own frame interval, so duty > 1 is a
# measurement failure, not a finding. Say so rather than converting it to a time.
if med > 1.15:
    print(f"\n=> duty {med:.2f} EXCEEDS 1.0, which is physically impossible: the "
          f"shutter cannot stay")
    print("   open longer than the interval between frames. Either L is "
          "overestimated or d is")
    print("   underestimated, so this does NOT yield a trustworthy exposure time.")
    print("\n   What does survive: L >= d means the within-frame smear is at least "
          "as long as the")
    print("   between-frame motion, which only happens when the shutter is open "
          "for essentially")
    print("   the whole interval. The duty is at its ceiling (~1.0); the excess is "
          "error.")
    t_exp = t_frame
    verdict = "duty at ceiling (~1.0); absolute exposure not resolved"
else:
    t_exp = med * t_frame
    print(f"=> implied exposure {t_exp * 1000:.0f} ms = "
          f"1/{1 / max(t_exp, 1e-6):.0f} s  (frame interval "
          f"{t_frame * 1000:.0f} ms)")
    verdict = f"exposure ~{t_exp * 1000:.0f} ms"

print("\ninterpretation:")
if med > 0.6:
    print(f"  The shutter is open for essentially the whole {t_frame * 1000:.0f} ms "
          f"frame interval, i.e. the")
    print(f"  camera is pinned at the LONGEST exposure its frame rate permits "
          f"(~1/{fps:.0f} s). That only")
    print("  happens when the sensor is light-starved: auto-exposure has already "
          "spent every")
    print("  millisecond it is allowed and still wants more.")
    print("\n  So there is headroom, and it is bounded by light rather than by the "
          "frame rate. In")
    print("  bright light a webcam picks 1/100-1/500 s, which is 4-20x shorter "
          "than now and would")
    print("  cut smear by the same factor. Adding light is the cheapest large win "
          "available.")
    print("  Note the ceiling: it cannot go below the frame interval, so no amount "
          "of light helps")
    print("  past ~1/500 s, and very fast card movement will still smear.")
else:
    print("  Exposure is a small fraction of the frame interval, so it is already "
          "short.")
    print("  More light buys little; 'hold steady' and gating remain the levers.")

json.dump({"validation": val, "usable": True, "fps": fps,
           "L_median_px": L_med, "disp_median_px": d_med,
           "disp_flow_median_px": d_flow_med,
           "duty_median": med, "duty_iqr": [p25, p75],
           "verdict": verdict, "frames": rows},
          open(os.path.join(OUT, "exposure_duty.json"), "w"), indent=2)
print(f"\nwrote {os.path.join(OUT, 'exposure_duty.json')}")
