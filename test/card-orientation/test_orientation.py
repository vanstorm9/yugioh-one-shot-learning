"""python test/card-orientation/test_orientation.py

`_rectify` warps a detector quad to a portrait crop, but a quad carries no sense of which end
is the top: a card seen from the opponent's side of the table rectifies upside down. Measured
over 600 confirmed crops of the YouTube mine, 45-48% come out rotated 180 (two independent
cues agree), while every gallery scan the index is built from is upright. So roughly half of
all real queries were being matched against an anchor in the wrong orientation.

The first assertion is deliberately blind to the orientation cue under test: it rectifies a
frame that contains an upside-down scan and checks the result correlates better with the
original scan than with its 180 rotation. That fails on an unfixed `_rectify` whatever the
cue does internally.

The second half pins the cue itself, on the gallery scans, which are upright by construction.
"""
import glob
import os
import random
import sys

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from recognize import _rectify, upright_score  # noqa: E402

PAD = 40


def framed(card_bgr):
    """Drop a card into a larger frame and return (frame, quad) in the detector's corner order."""
    h, w = card_bgr.shape[:2]
    frame = np.full((h + 2 * PAD, w + 2 * PAD, 3), 60, np.uint8)
    frame[PAD:PAD + h, PAD:PAD + w] = card_bgr
    quad = np.float32([[PAD, PAD], [PAD + w, PAD], [PAD + w, PAD + h], [PAD, PAD + h]])
    return frame, quad


def corr(a, b):
    """Normalised correlation between two crops, compared at a common size."""
    a = cv2.cvtColor(cv2.resize(a, (80, 116)), cv2.COLOR_BGR2GRAY).astype(np.float32).ravel()
    b = cv2.cvtColor(cv2.resize(b, (80, 116)), cv2.COLOR_BGR2GRAY).astype(np.float32).ravel()
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def main():
    scans = random.Random(4).sample(glob.glob("./cardDatabaseFull/*/*.jpg"), 60)

    # 1. an upside-down card must rectify back to upright -- ground truth is the scan itself
    righted = 0
    for p in scans:
        card = cv2.resize(cv2.imread(p), (160, 233))
        frame, quad = framed(cv2.rotate(card, cv2.ROTATE_180))
        out = _rectify(frame, quad)
        if corr(out, card) > corr(out, cv2.rotate(card, cv2.ROTATE_180)):
            righted += 1
    print(f"upside-down scans rectified back to upright: {righted}/{len(scans)}")
    assert righted >= int(0.9 * len(scans)), (
        f"_rectify left {len(scans)-righted}/{len(scans)} cards upside down")

    # 2. an already-upright card must be left alone
    kept = 0
    for p in scans:
        card = cv2.resize(cv2.imread(p), (160, 233))
        frame, quad = framed(card)
        out = _rectify(frame, quad)
        if corr(out, card) > corr(out, cv2.rotate(card, cv2.ROTATE_180)):
            kept += 1
    print(f"upright scans left upright:                  {kept}/{len(scans)}")
    assert kept >= int(0.9 * len(scans)), f"_rectify flipped {len(scans)-kept} upright cards"

    # 3. the cue itself, on cards whose orientation is known by construction
    pos = [upright_score(cv2.imread(p)) for p in scans]
    neg = [upright_score(cv2.rotate(cv2.imread(p), cv2.ROTATE_180)) for p in scans]
    acc = (sum(s > 0 for s in pos) + sum(s < 0 for s in neg)) / (2 * len(scans))
    print(f"upright_score accuracy on gallery scans:     {100*acc:.1f}%")
    assert acc >= 0.95, f"orientation cue only {100*acc:.1f}% accurate on clean scans"
    assert np.median(pos) > 0 > np.median(neg), "cue does not separate the two orientations"

    print("OK")


if __name__ == "__main__":
    main()
