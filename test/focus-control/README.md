# Autofocus for live capture: wrong lever, and unavailable anyway

Asks whether the live script should drive the webcam's focus to reduce blur.

```bash
python3 test_blur_type.py          # is the blur defocus or motion?
```

The answer is no, for three independent measured reasons. The underlying instinct
— fix blur at capture time rather than compensating afterwards — is right, and the
last section says where it does pay.

---

## Why capture-time fixes are worth taking seriously

Post-hoc recovery has a hard ceiling that earlier tests ran straight into. Best-frame
and temporal fusion failed because the truth ranked 1st on **0 of 891 frames** for 3
of 4 cards: the information was never captured, so no reranking could recover it.
Sharp crops retrieve at 100%; unreadable crops cap near 50%. Moving a crop across
that boundary beats any amount of reweighting.

So the question is a good one. It just has an inconvenient answer.

## 1. The blur is motion, not defocus

Defocus attenuates all orientations equally; motion attenuates across the
direction of travel and barely along it. Card art is itself anisotropic (text,
borders, stars), so the control is per-card and sharpness-matched: take the same
card's clean database scan, blur it **isotropically** until its Laplacian variance
matches the query, and measure that. This is the "if the blur were pure defocus"
null.

| set | median lapvar | query anisotropy | defocus null | ratio | motion-dominated |
|---|---|---|---|---|---|
| eval_real | 981.0 | 1.16 | 1.16 | **1.01** | 0/33 |
| eval_video | 32.2 | 1.59 | 1.04 | **1.54** | **12/19** |

`eval_real` matches its null to two decimals (1.16 vs 1.16, ratio 1.01), which is
the method validating itself on crops whose blur genuinely is mild defocus. The
failing video crops sit far above their null. The worst are extreme:

| card | anisotropy ratio |
|---|---|
| Stardust-Dragon | 5.68, 4.63, 4.46, 4.04, 4.02, 3.70 |
| Arcana-Knight-Joker | 2.91, 2.84, 2.47 |

Stardust Dragon is one of the cards the truth never once ranked 1st on across 891
frames. This is why: it was being smeared by movement throughout. No lens position
fixes that.

## 2. OpenCV on macOS cannot set focus, or anything else

Probing camera 0 (AVFoundation backend, 1920×1080):

| property | value | settable |
|---|---|---|
| AUTOFOCUS | 0.000 | **no** |
| FOCUS | 0.000 | **no** |
| AUTO_EXPOSURE | 0.000 | **no** |
| EXPOSURE | 0.000 | **no** |
| GAIN | 0.000 | **no** |
| WB_TEMPERATURE | 0.000 | **no** |

Every property reads 0.000 and refuses to move. OpenCV's macOS backend does not
plumb UVC camera controls through; these work on Linux/V4L2, not here. Real
control on macOS means AVFoundation directly (`setFocusModeLockedWithLensPosition:`,
`setExposureModeCustomWithDuration:ISO:`) via PyObjC — a separate capture path, not
a flag on `cv2.VideoCapture`.

## 3. Format selection does not shorten exposure either

Resolution *is* honoured, so it looked like a way to reach a faster format:

| requested | actual | reported fps | **measured fps** |
|---|---|---|---|
| 1920×1080 | 1920×1080 | 15.0 | **30.0** |
| 1280×720 | 1280×720 | 15.0 | **30.0** |
| 640×480 | 640×480 | 15.0 | **30.1** |
| 320×240 | 640×480 (clamped) | 15.0 | 33.1 |

Measured rate is 30 fps at every resolution — `CAP_PROP_FPS`'s 15.0 is stale
metadata, not the real rate. Exposure is therefore already capped near 1/30 s and
dropping resolution buys nothing. (Resolution does not matter for accuracy anyway:
crops are resized to 224 before the encoder sees them.)

## What to do instead

**Add light.** With auto-exposure uncontrollable, the only way to shorten the
shutter is to give the camera a brighter scene; it will then stop trading exposure
time for brightness. Free, no code, and it targets the measured dominant cause.

**Gate on anisotropy, not just sharpness.** The metric above cleanly separates the
two sets (1.01 vs 1.54) and flags the unidentifiable crops at 2.5–5.7, so it is a
usable rejection signal. Adding it to the existing confidence gate would suppress
exactly the frames nothing can identify and route them to the "hold steady" hint —
extending the mechanism that already took video precision from 1.9% to 63.3%.

This also **validates the existing amber hint**: "hold steady" is the literally
correct instruction for motion blur, which is the dominant failure. Blur is best
used to decide whether to answer and what to tell the user, which is the same
conclusion `test/blur-routing/` reached from a different direction.

**If programmatic control is still wanted**, PyObjC/AVFoundation is the honest
path, and the property to drive is **exposure duration, not focus** — locking a
short shutter and letting ISO rise trades motion smear for noise, and DINOv2
tolerates noise far better than smear. Worth doing only after light and gating are
exhausted.

## Caveats

- 19 video crops from one recording session and one camera. The motion-dominance
  finding is specific to this footage; a different camera in brighter light could
  easily be defocus-limited instead.
- The anisotropy measure cannot distinguish camera shake from card movement, and
  says nothing about direction consistency over time.
- 7 of 19 video crops are *not* motion-dominated, so focus control would help a
  minority — just not the failures that matter most.
- The probe covers the built-in camera only. An external UVC webcam on the same
  Mac would likely report the same, since the limitation is the backend, but that
  was not tested.
