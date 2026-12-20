"""python test/aug-match/test_aug_match.py  (needs cardDatabaseFull/ and the broadcast bg pool)

Covers the two things the augmentation-matching work depends on being true:
the renderer's crop geometry varies the way real detector boxes do, and the drift metric
reads ~chance when it is handed two samples of the same distribution.
"""
import glob
import json
import os
import random
import sys

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, ROOT)
import broadcast_aug  # noqa: E402
from aug_drift import (FEATURES, c2st, null_floor, per_feature,  # noqa: E402
                       style_features, var_ratio)

SCANS = sorted(glob.glob(os.path.join(ROOT, "cardDatabaseFull", "*", "*.jpg")))


def _aspects(cfg, n=50, seed=5):
    random.seed(seed)
    np.random.seed(seed)
    scans = [cv2.imread(p) for p in random.Random(seed).sample(SCANS, n)]
    random.seed(seed)
    np.random.seed(seed)
    return np.array([style_features(broadcast_aug.broadcast(im, defects=True, cfg=cfg))["aspect"]
                     for im in scans if im is not None])


def test_symmetric_padding_pins_the_aspect_ratio():
    """The bug: one pad draw for all four sides makes every crop the scan's own aspect.

    Left in as the thing the fix is measured against — a crop set this tight in aspect is
    identifiable by that feature alone, whatever else matches.
    """
    a = _aspects({"card_h_lo": 240, "card_h_hi": 660})
    assert a.std() < 0.03, f"expected a near-constant aspect from symmetric padding, got sd {a.std():.3f}"


def test_anisotropic_padding_spreads_the_aspect_ratio():
    """pad_aniso must reproduce the spread real rectified OBB crops have (sd ~0.14)."""
    a = _aspects({"card_h_lo": 240, "card_h_hi": 660, "pad_aniso": 0.7})
    assert a.std() > 0.08, f"pad_aniso did not vary the aspect ratio: sd {a.std():.3f}"
    assert 1.1 < a.mean() < 1.7, f"aspect mean {a.mean():.3f} left the plausible card range"


def test_defaults_consume_no_extra_draws():
    """grain, sharpening and pad_aniso are off by default and must not shift the RNG stream.

    Two renders of the same scan, same seed, one through DEFAULTS and one through an explicit
    copy of DEFAULTS, have to be identical — if a guard were dropped, the probability check
    would consume a draw and every later value would move.
    """
    im = cv2.imread(SCANS[0])
    random.seed(11); np.random.seed(11)
    a = broadcast_aug.broadcast(im, defects=True)
    random.seed(11); np.random.seed(11)
    b = broadcast_aug.broadcast(im, defects=True, cfg=dict(broadcast_aug.DEFAULTS))
    assert np.array_equal(a, b), "an explicit DEFAULTS cfg rendered differently from no cfg"


def test_card_height_range_is_honoured():
    """A fitted profile's card_h range is what puts renders at the real crop's resolution."""
    random.seed(2); np.random.seed(2)
    scans = [cv2.imread(p) for p in random.Random(2).sample(SCANS, 30)]
    hs = [broadcast_aug.broadcast(im, cfg={"card_h_lo": 300, "card_h_hi": 320,
                                           "pad_lo": 0.0, "pad_hi": 0.0}).shape[0]
          for im in scans if im is not None]
    assert 295 <= min(hs) and max(hs) <= 325, f"rendered heights {min(hs)}-{max(hs)} left 300-320"


def test_metric_reads_chance_on_one_distribution():
    """Two halves of one real bank must score ~0.5, or no gap number below means anything."""
    from tune_broadcast_aug import load_real
    try:
        X, _ = load_real("webcam", 600, 0)
    except SystemExit:
        print("  skip: no webcam crop bank (run build_crop_banks.py)")
        return
    f = null_floor(X, seed=0)
    assert 0.40 <= f["c2st"] <= 0.60, f"null floor c2st {f['c2st']:.3f} is not near chance"
    assert f["mean_w1_sigma"] < 0.20, f"null floor w1 {f['mean_w1_sigma']:.3f} is too high"


def test_metric_separates_an_obviously_wrong_render():
    """And it must still fire: a grossly mis-sized, over-blurred render has to score high."""
    from tune_broadcast_aug import load_real, render_features
    try:
        X, _ = load_real("webcam", 400, 0)
    except SystemExit:
        print("  skip: no webcam crop bank")
        return
    scans = [cv2.imread(p) for p in random.Random(0).sample(SCANS, 120)]
    bad = render_features({"card_h_lo": 40, "card_h_hi": 60, "blur_p": 1.0,
                           "blur_sigma_lo": 2.0, "blur_sigma_hi": 3.0}, scans, True, 1)
    acc, _ = c2st(X, bad, seed=0)
    assert acc > 0.85, f"c2st {acc:.3f} failed to flag a render that is plainly wrong"


def _gauss(mu, sd, seed, n=600):
    return np.random.default_rng(seed).normal(mu, sd, (n, len(FEATURES))).astype(np.float32)


def test_widening_the_spread_cannot_lower_the_measured_distance():
    """The scale fix. Distance is divided by the REAL set's sigma, not the pooled sigma.

    Under a pooled scale this is non-monotonic: a render carrying a mean offset can shrink
    its own score by becoming *more* variable, because its spread sits in the denominator.
    That paid the tuner to over-disperse, which is the augmenter's standing defect.
    """
    real = _gauss(0.0, 1.0, 0)
    d = [float(np.mean([f["w1_sigma"] for f in per_feature(real, _gauss(1.0, sd, 1))]))
         for sd in (1.0, 2.0, 3.0, 4.0)]
    assert all(b > a for a, b in zip(d, d[1:])), f"w1/sigma is not monotonic in spread: {d}"


def test_var_ratio_is_zero_only_when_the_spreads_agree():
    """And the term that reads spread directly must be blind to a mean shift alone."""
    real = _gauss(0.0, 1.0, 0)
    assert np.mean(var_ratio(real, _gauss(0.0, 1.0, 1))) < 0.10
    assert np.mean(var_ratio(real, _gauss(5.0, 1.0, 1))) < 0.10, "var_ratio reacted to a mean shift"
    assert np.mean(var_ratio(real, _gauss(0.0, 3.0, 1))) > 0.80, "var_ratio missed a 3x spread"
    assert np.mean(var_ratio(real, _gauss(0.0, 1 / 3, 1))) > 0.80, "var_ratio missed a narrow spread"


if __name__ == "__main__":
    if not SCANS:
        raise SystemExit("needs cardDatabaseFull/")
    broadcast_aug.set_bg_subset(200, seed=0)
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"  ok  {fn.__name__}")
    print(f"{len(fns)} passed")
