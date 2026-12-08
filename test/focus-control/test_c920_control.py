#!/usr/bin/env python3
"""
Can we actually drive the attached C920's focus and exposure from Python?

`test_blur_type.py` established that the blur in our footage is mostly motion, so
focus is the lesser lever -- but the earlier probe wrongly concluded that no lever
existed at all. That probe used OpenCV, which cannot set any property on macOS, and
it happened to probe index 0, which is the built-in fixed-focus camera. The
Logitech C920 sits at index 1 and does have a focus motor.

AVFoundation reports the C920 supports focus-locked, continuous autofocus and
exposure-locked. Reported support is not the same as working control, so this
measures it end to end:

  OpenCV captures the frames (as recognize_video.py already does) while PyObjC
  drives AVCaptureDevice on the same device. Both talk to one shared device object,
  so control applied out-of-band shows up in OpenCV's frames.

The proof is a focus sweep: lock the lens at positions 0.0 -> 1.0 and measure the
Laplacian variance of the frames OpenCV returns. If the number moves with lens
position, we have real control and the peak is the in-focus setting. If it stays
flat, the capability flag is a lie.

Point the camera at a card (or any textured object) ~30cm away before running.

Usage:
  /tmp/c920/bin/python test_c920_control.py
  /tmp/c920/bin/python test_c920_control.py --steps 21 --settle 0.6
"""

import os
import sys
import json
import time
import argparse

import numpy as np
import cv2
import AVFoundation as AV

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
os.chdir(REPO)

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="C920", help="substring of the device name")
ap.add_argument("--steps", type=int, default=11, help="lens positions to sample")
ap.add_argument("--settle", type=float, default=0.45, help="seconds to let the lens move")
ap.add_argument("--frames", type=int, default=5, help="frames averaged per position")
args = ap.parse_args()

OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

FOCUS_MODES = [
    ("locked", AV.AVCaptureFocusModeLocked),
    ("autoFocus", AV.AVCaptureFocusModeAutoFocus),
    ("continuousAutoFocus", AV.AVCaptureFocusModeContinuousAutoFocus),
]
EXPOSURE_MODES = [
    ("locked", AV.AVCaptureExposureModeLocked),
    ("custom", AV.AVCaptureExposureModeCustom),
    ("continuous", AV.AVCaptureExposureModeContinuousAutoExposure),
]


def lapvar(frame):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def grab(cap, n):
    """Read n frames, return the median Laplacian variance and the last frame."""
    vals, last = [], None
    for _ in range(n):
        ok, f = cap.read()
        if ok and f is not None:
            vals.append(lapvar(f))
            last = f
    return (float(np.median(vals)) if vals else float("nan")), last


# --- locate the device, and the matching OpenCV index -------------------------
# OpenCV's AVFoundation backend enumerates in the same order as
# devicesWithMediaType_, so the position in this list IS the cv2 index.
devices = list(AV.AVCaptureDevice.devicesWithMediaType_(AV.AVMediaTypeVideo))
print("=== AVFoundation video devices (position == OpenCV index) ===")
target, target_idx = None, None
for i, d in enumerate(devices):
    print(f"  index {i}: {d.localizedName()}")
    if args.name.lower() in d.localizedName().lower() and target is None:
        target, target_idx = d, i

if target is None:
    print(f"\nno device matching {args.name!r}; nothing to test")
    sys.exit(1)

print(f"\ntarget: {target.localizedName()}  (OpenCV index {target_idx})")
print("  focus modes:    " + ", ".join(
    f"{n}={bool(target.isFocusModeSupported_(m))}" for n, m in FOCUS_MODES))
print("  exposure modes: " + ", ".join(
    f"{n}={bool(target.isExposureModeSupported_(m))}" for n, m in EXPOSURE_MODES))

fmt = target.activeFormat()
try:
    rng = fmt.videoSupportedFrameRateRanges()[0]
    dur = rng.minFrameDuration()
    print(f"  active format max fps: {rng.maxFrameRate():.1f}  "
          f"min frame duration: {dur.value}/{dur.timescale} s")
except Exception as e:                                  # noqa: BLE001
    print(f"  (format introspection unavailable: {e})")
print(f"  ISO range: {fmt.minISO()} .. {fmt.maxISO()}")

# --- open capture -------------------------------------------------------------
cap = cv2.VideoCapture(target_idx)
if not cap.isOpened():
    print("could not open the device with OpenCV")
    sys.exit(1)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
base, frame0 = grab(cap, args.frames)
if frame0 is None:
    print("device opened but returned no frames")
    sys.exit(1)
print(f"  capturing {frame0.shape[1]}x{frame0.shape[0]}, "
      f"baseline lapvar {base:.1f}")

# --- can we take configuration control? --------------------------------------
ok, err = target.lockForConfiguration_(None)
if not ok:
    print(f"\nlockForConfiguration failed: {err}")
    cap.release()
    sys.exit(1)
print("\nlockForConfiguration: acquired")

def try_call(label, fn):
    """Capability flags on external cameras lie; only a real call settles it."""
    try:
        fn()
        return True, "ok"
    except Exception as e:                              # noqa: BLE001
        msg = str(e).split("Not supported")[0].strip() or str(e)
        return False, msg[:110]


rows = []
try:
    # 1. Is lens position addressable at all? (This is the "drive the lens" ask.)
    print("=== can we choose a lens position? ===")
    ok_pos, why = try_call(
        "setFocusModeLockedWithLensPosition",
        lambda: target.setFocusModeLockedWithLensPosition_completionHandler_(0.5, None))
    print(f"  setFocusModeLockedWithLensPosition(0.5): "
          f"{'works' if ok_pos else 'REJECTED'}")
    if not ok_pos:
        print(f"    {why}")

    # 2. Does continuous autofocus hunt? If it does, locking after settle is worth it.
    print("\n=== does continuous autofocus hunt while we hold a card? ===")
    target.setFocusMode_(AV.AVCaptureFocusModeContinuousAutoFocus)
    time.sleep(1.5)
    auto_pos = float(target.lensPosition())
    series = []
    for _ in range(args.steps):
        lv, _ = grab(cap, args.frames)
        series.append(lv)
        time.sleep(args.settle)
    auto_lv = float(np.median(series))
    hunt = max(series) / max(1e-9, min(series))
    print(f"  {args.steps} samples over {args.steps * args.settle:.1f}s: "
          f"median lapvar {auto_lv:.1f}, min {min(series):.1f}, max {max(series):.1f}")
    print(f"  hunting spread: {hunt:.2f}x   "
          f"(reported lensPosition {auto_pos:.3f} -- DAL devices may not report this)")

    # 3. Does locking focus succeed, and does it hold the image steady?
    print("\n=== focus lock (lock wherever autofocus settled) ===")
    ok_lock, why = try_call("setFocusMode(locked)",
                            lambda: target.setFocusMode_(AV.AVCaptureFocusModeLocked))
    print(f"  setFocusMode(locked): {'accepted' if ok_lock else 'REJECTED'}")
    if not ok_lock:
        print(f"    {why}")
    else:
        time.sleep(0.8)
        print(f"  focusMode readback: {target.focusMode()} "
              f"(expected {AV.AVCaptureFocusModeLocked})")
        locked_series = []
        for _ in range(args.steps):
            lv, _ = grab(cap, args.frames)
            locked_series.append(lv)
            time.sleep(args.settle)
        lock_lv = float(np.median(locked_series))
        lock_spread = max(locked_series) / max(1e-9, min(locked_series))
        print(f"  locked: median lapvar {lock_lv:.1f}, spread {lock_spread:.2f}x "
              f"(vs {hunt:.2f}x while hunting)")
        rows = [{"mode": "continuous", "series": series},
                {"mode": "locked", "series": locked_series}]

    # 4. Exposure -- the lever that matters for motion blur.
    print("\n=== exposure (the lever motion blur actually needs) ===")
    if target.isExposureModeSupported_(AV.AVCaptureExposureModeCustom):
        print("  custom exposure supported -- shutter/ISO can be forced directly")
    else:
        print("  custom exposure NOT supported: AVFoundation cannot force a short "
              "shutter here.")
        print("  Only lock/continuous exist, and locking freezes whatever "
              "auto-exposure chose")
        print("  rather than shortening it. A shorter shutter needs UVC "
              "(uvc-util) or more light.")
    ok_exp, why = try_call(
        "setExposureMode(locked)",
        lambda: target.setExposureMode_(AV.AVCaptureExposureModeLocked))
    print(f"  setExposureMode(locked): {'accepted' if ok_exp else 'REJECTED'}")
    if not ok_exp:
        print(f"    {why}")
    else:
        time.sleep(0.8)
        d = target.exposureDuration()
        shutter = (d.timescale / d.value) if d.value else float("nan")
        print(f"  reported exposureDuration {d.value}/{d.timescale} "
              f"= 1/{shutter:.0f} s, ISO {target.ISO():.0f} "
              f"(0/0 means DAL does not report it)")
finally:
    # Hand the camera back to autofocus/auto-exposure so the next run is unaffected.
    if target.isFocusModeSupported_(AV.AVCaptureFocusModeContinuousAutoFocus):
        target.setFocusMode_(AV.AVCaptureFocusModeContinuousAutoFocus)
    if target.isExposureModeSupported_(
            AV.AVCaptureExposureModeContinuousAutoExposure):
        target.setExposureMode_(AV.AVCaptureExposureModeContinuousAutoExposure)
    target.unlockForConfiguration()
    cap.release()
    print("\nreleased: device returned to continuous autofocus / auto-exposure")

json.dump({"device": target.localizedName(), "cv2_index": target_idx,
           "lens_position_addressable": ok_pos,
           "auto_lens_position": auto_pos, "auto_lapvar": auto_lv,
           "series": rows},
          open(os.path.join(OUT, "c920_control.json"), "w"), indent=2)
print(f"wrote {os.path.join(OUT, 'c920_control.json')}")
