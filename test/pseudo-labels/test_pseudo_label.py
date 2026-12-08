#!/usr/bin/env python3
"""
Regression test for stream_detector_data.pseudo_label.

Measured on the hand-labelled val frames, the teacher's labels taught ~19% of
real cards as background: it boxes whole playmats as one "card" (which also
shields the real cards under it from masking), and unsure cards below the mask
band went untouched. Each case below is one of those failure modes, with a
fake teacher so the test needs no weights.

  python test/pseudo-labels/test_pseudo_label.py
"""
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
import stream_detector_data as S

W, H = 1000, 1000


class _Det:
    def __init__(self, boxes):
        import torch
        self.conf = torch.tensor([c for _, c in boxes], dtype=torch.float32)
        self.cls = torch.zeros(len(boxes))
        self.xyxyxyxy = torch.tensor([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
                                      for (x0, y0, x1, y1), _ in boxes], dtype=torch.float32)


class FakeTeacher:
    """Returns fixed detections, filtered by the conf the caller asks for."""
    def __init__(self, boxes):
        self.boxes = boxes

    def __call__(self, img, imgsz, conf, verbose):
        r = type("R", (), {})()
        r.obb = _Det([b for b in self.boxes if b[1] >= conf])
        return [r]


def label(boxes):
    img = np.random.default_rng(0).integers(0, 255, (H, W, 3), dtype=np.uint8)
    return img, S.pseudo_label(FakeTeacher(boxes), img)


def greyed(img, out, box):
    x0, y0, x1, y1 = box
    return not np.array_equal(img[y0:y1, x0:x1], out[y0:y1, x0:x1])


CARD = (100, 100, 160, 185)                      # ~0.5% of the frame
failures = []

# A playmat-sized box must not become a label, and must not shield the card under it.
img, res = label([((50, 50, 600, 600), 0.65), (CARD, 0.9), ((300, 300, 360, 385), 0.08)])
n_labels = len(res[1]) if res else 0
if n_labels != 1:
    failures.append(f"playmat box: expected 1 label (the card), got {n_labels}")
if res and not greyed(img, res[0], (300, 300, 360, 385)):
    failures.append("playmat box: unsure card inside it was not greyed out")

# An unsure card at conf 0.08 (below the old 0.15 mask band) is greyed, not left as background.
img, res = label([(CARD, 0.9), ((400, 400, 460, 485), 0.08)])
if not res or not greyed(img, res[0], (400, 400, 460, 485)):
    failures.append("conf-0.08 card was left as background")

# A frame where the teacher is mostly unsure is skipped rather than half-labelled.
img, res = label([(CARD, 0.9)] + [((200 + 70 * i, 600, 260 + 70 * i, 685), 0.3) for i in range(3)])
if res is not None:
    failures.append("frame with 3 unsure vs 1 confident card was not skipped")

# A clean frame is unchanged: every card labelled, nothing greyed.
img, res = label([(CARD, 0.9), ((400, 400, 460, 485), 0.8)])
if not res or len(res[1]) != 2 or not np.array_equal(img, res[0]):
    failures.append("clean frame was not passed through unchanged")

for f in failures:
    print("FAIL", f)
print("ok" if not failures else f"{len(failures)} failure(s)")
sys.exit(1 if failures else 0)
