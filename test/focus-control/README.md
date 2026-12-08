# Autofocus for live capture: right instinct, wrong knob — and a real bug found

Asks whether the live script should drive the webcam's focus to reduce blur.

```bash
python3 test_blur_type.py                       # is the blur defocus or motion?
python3 test_exposure_duty.py                   # how long is the shutter open?
/tmp/c920/bin/python test_c920_control.py       # what can the attached C920 be told?
```

`test_c920_control.py` needs PyObjC alongside cv2:
`python3 -m venv --system-site-packages /tmp/c920 && /tmp/c920/bin/pip install pyobjc-framework-AVFoundation`

The answer on focus is still no, but for a sharper reason than the first version of
this file gave, and the investigation turned up a concrete defect plus a quantified
fix. **Two claims in the earlier version of this README were wrong; both are
corrected below and marked.**

---

## Why capture-time fixes are worth taking seriously

Post-hoc recovery has a hard ceiling that earlier tests ran straight into. Best-frame
and temporal fusion failed because the truth ranked 1st on **0 of 891 frames** for 3
of 4 cards: the information was never captured, so no reranking could recover it.
Sharp crops retrieve at 100%; unreadable crops cap near 50%. Moving a crop across
that boundary beats any amount of reweighting.

So the question is a good one.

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

`eval_real` matches its null to two decimals, which is the method validating itself
on crops whose blur genuinely is mild defocus. The failing video crops sit far above
their null. The worst are extreme:

| card | anisotropy ratio |
|---|---|
| Stardust-Dragon | 5.68, 4.63, 4.46, 4.04, 4.02, 3.70 |
| Arcana-Knight-Joker | 2.91, 2.84, 2.47 |

Stardust Dragon is one of the cards the truth never once ranked 1st on across 891
frames. This is why: it was being smeared by movement throughout. No lens position
fixes that.

## 2. There *is* an attached camera with a focus motor — index 1, not 0

**Correction.** The first version of this file probed "camera 0" and concluded no
controllable camera existed. Camera 0 is the built-in fixed-focus MacBook camera. A
Logitech **HD Pro Webcam C920** is attached and sits at **index 1**:

```
index 0: MacBook Pro Camera      [Apple Inc.]
index 1: HD Pro Webcam C920      [Unknown]
```

AVFoundation enumerates in the same order OpenCV indexes, and the two report very
different capabilities:

| | built-in (index 0) | **C920 (index 1)** |
|---|---|---|
| focus: locked | no | **yes** |
| focus: continuous autofocus | no | **yes** |
| focus: one-shot autoFocus | no | no |
| exposure: locked | no | **yes** |
| exposure: custom (shutter + ISO) | no | no |

**Correction.** The earlier caveat said an external webcam "would likely report the
same, since the limitation is the backend". That was wrong: the limitation is partly
the backend and partly the device, and the C920 does expose controls the built-in
does not.

## 3. But reported support is not control: you can lock focus, not choose it

Capability flags on external cameras overpromise. Calling the APIs settles it:

| call | result |
|---|---|
| `setFocusModeLockedWithLensPosition_(0.5)` | **rejected** — `NSInvalidArgumentException` on `AVCaptureDALDevice` |
| `setFocusMode_(Locked)` | accepted, `focusMode` reads back as Locked |
| `setExposureMode_(Locked)` | accepted |
| `exposureDuration` / `ISO` readback | `0/0` and `0` — DAL devices do not report them |
| `activeFormat.minISO/maxISO` | `0.0 .. 0.0` |

External UVC cameras go through the Device Abstraction Layer, and DAL implements
lock/unlock but not the lens-position and custom-exposure setters (those are
built-in-camera and iOS APIs). So the achievable gesture is *"let autofocus settle,
then freeze it"* — not *"sweep the lens and pick the sharpest"*. And with no
`exposureDuration` readback, there is no way to even observe the shutter, let alone
set it.

Measured effect of freezing, pointed at a static scene:

| mode | median lapvar | spread over 5 s |
|---|---|---|
| continuous autofocus | 27.5 | 1.17× |
| locked | 28.3 | **1.04×** |

Locking does steady the image, but 1.17× → 1.04× on a static scene is a small effect
and this was measured without a card in frame, so treat it as suggestive only.

OpenCV, for its part, still cannot set **any** property on **either** camera
(`AUTOFOCUS`, `FOCUS`, `AUTO_EXPOSURE`, `EXPOSURE`, `GAIN`, `ZOOM` all refuse). That
part of the original finding holds, and it holds for the C920 too — control needs
PyObjC alongside OpenCV, not a flag on `cv2.VideoCapture`.

## 4. The shutter is pinned wide open, which is why light is the lever

The "add light" advice in the first version was an inference, not a measurement. It
is now measured, via an identity that removes the unknown card velocity. For an
object moving at velocity `v`, smear *within* a frame is `L = v·t_exposure` and
displacement *between* frames is `d = v·t_frame`, so

```
L / d  =  t_exposure / t_frame  =  duty cycle
```

`v` cancels. `L` comes from the cepstrum (linear motion blur puts periodic nulls in
the power spectrum, hence a negative cepstral peak at radius `L`), validated first on
synthetic blur of known length:

| true L | 5 | 8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|
| estimated (0°) | 5.0 | 9.0 | 13.0 | 17.0 | 25.0 | 33.0 |
| estimated (45°) | 4.2 | 9.9 | 12.7 | 17.0 | 25.5 | 32.5 |

12/12 within 25%, median relative error **6%**. On the real footage:

| quantity | value |
|---|---|
| smear L (cepstrum) | 25.3 px |
| displacement d (template matching) | 20.0 px |
| displacement d (optical flow) | 18.0 px |
| **duty cycle L/d** | **1.16** (IQR 0.61–2.85) |

Optical flow was tried first and gave d = 11.9 px, duty 1.93. Template matching is
the right tool here — consecutive frames carry near-identical blur, so the NCC peak
still lands on the true shift, while flow degrades badly on smeared input. It raised
d to 20.0 px and brought duty from 1.93 to 1.16.

**1.16 is physically impossible** — a shutter cannot stay open longer than the
interval between frames — so this does not yield a trustworthy absolute exposure. It
is reported as impossible rather than converted to a time. What survives is the
inequality: `L ≥ d` means within-frame smear is at least as long as between-frame
motion, which happens only when the shutter is open for essentially the entire
interval. The duty is at its **ceiling of ~1.0** and the excess is error.

At the real 26 fps that means an exposure of ~38 ms ≈ 1/26 s: auto-exposure has
already spent every millisecond the frame rate allows and still wants more. That is
the signature of a light-starved sensor, and it makes the headroom concrete — in
bright light a webcam picks 1/100–1/500 s, **4–20× shorter**, cutting smear by the
same factor.

## 5. A real bug: saved footage carries a 5× wrong frame rate

Working out the frame interval exposed a defect. `recognize_video.py` stamped saved
clips with `cv2.CAP_PROP_FPS`, which webcams report wrongly:

| camera | `CAP_PROP_FPS` reports | actually delivers |
|---|---|---|
| built-in (index 0) | **5.00** | 25.7 |
| C920 (index 1) | **15.00** | 29.8 |

Stable across the session and unchanged after reading 60 frames, so it is wrong
metadata rather than a warm-up artefact. Both `test-vid/0.mp4` and `test-vid/1.mp4`
therefore declare 5 fps while their frames are ~38 ms apart. The clips play back ~5×
slow, and it nearly corrupted the analysis above: taking 5 fps at face value gives a
200 ms frame interval and an "exposure" of 385 ms, overstating it by 5×.

Fixed in `recognize_video.py` by clamping implausible camera rates. Pixels are
unaffected — only timing metadata — so the existing eval numbers stand.

## What to do

**Record on the C920 (index 1), not the default index 0.** `--source` defaults to
`0`, which is the fixed-focus built-in with the worse sensor. The C920 has working
continuous autofocus and measurably delivers 29.8 fps against the built-in's 25.7.
This is a one-character change and is the only reason focus enters the picture at
all — as *autofocus that already works*, not as something to drive.

**Add light.** Now quantified rather than assumed: the shutter is pinned at ~1/26 s
because the scene is dark, and bright light buys 4–20× less smear. Free, no code, and
it targets the measured dominant cause.

**Gate on anisotropy, not just sharpness.** The §1 metric separates the two sets
(1.01 vs 1.54) and flags the unidentifiable crops at 2.5–5.7, so it is a usable
rejection signal. Adding it to the existing confidence gate would suppress exactly
the frames nothing can identify and route them to the "hold steady" hint — extending
the mechanism that already took video precision from 1.9% to 63.3%.

This also **validates the existing amber hint**: "hold steady" is the literally
correct instruction for motion blur, which is the dominant failure. Blur is best used
to decide whether to answer and what to tell the user — the same conclusion
`test/blur-routing/` reached from a different direction.

**Not worth doing: driving the lens.** It is unavailable through AVFoundation on
external cameras (§3) and it targets defocus, which is not the problem (§1).

**Still untested: `uvc-util`.** Forcing a short shutter directly, rather than coaxing
auto-exposure with light, needs raw UVC (`exposure_time_absolute`). There is **no
Homebrew formula** for `uvc-util`, so it means building from source
(github.com/jtfrey/uvc-util; Command Line Tools are present). `libuvc` is in Homebrew
but needs libusb to claim an interface Apple's driver already holds. Worth trying
only if light and gating are exhausted — and it is a real possibility, not a dead
end, unlike the AVFoundation path.

## Caveats

- 19 video crops from one recording session and one camera. The motion-dominance
  finding is specific to this footage.
- The duty cycle is not a clean number: it exceeds 1.0, and only the inequality
  `L ≥ d` is load-bearing. The absolute exposure (~1/26 s) leans on the *measured*
  26 fps rather than on the duty estimate.
- The cepstral angle agrees with the gradient-minimum angle on only 50% of frames
  within 30° (chance ≈ 33%, median disagreement 28°). Above chance but weak, so `L`
  is partly tracking periodic card texture rather than pure smear. This is the main
  reason to distrust the exact duty value.
- The focus-lock stability measurement had no card in frame; 1.17× → 1.04× is a
  static-scene result.
- 7 of 19 video crops are *not* motion-dominated, so focus would help a minority —
  just not the failures that matter most.
- Whether the C920's autofocus actually converges on a held card was not tested; that
  needs a physical card in front of the lens.
