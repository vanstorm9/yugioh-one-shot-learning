"""python test/face-down/test_mat_zone_class.py  (synthetic, no assets needed)

A real face-up card on the table while the mat is being learned must not become a mat zone.
It used to: _observe/_grow learned every detection quad regardless of class, so the card was
stored with its own art as the reference patch, matched itself from then on, and was subtracted
before the recogniser ever saw it (observed as a 93-frame hole in demo_r11/duel_20261209).
"""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, ROOT)
from mat_baseline import MatBaseline  # noqa: E402

W, H = 1280, 720


def quad(cx, cy, w=120, h=170):
    return np.float32([[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2],
                       [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]])


def scene(n_zones=6):
    """Textured frame plus quads: n_zones printed mat zones then one real face-up card."""
    quads = np.stack([quad(200 + 150 * i, 200) for i in range(n_zones)] + [quad(400, 500)])
    frame = np.random.default_rng(0).integers(0, 255, (H, W, 3), dtype=np.uint8)
    for i, q in enumerate(quads):
        x, y = q.min(0).astype(int)
        w, h = (q.max(0) - q.min(0)).astype(int)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (40 * i % 255, 255 - 30 * i, 90 + 20 * i), -1)
        cv2.circle(frame, (x + w // 2, y + h // 2), 30, (255, 255, 255), 3)
    is_back = np.zeros(len(quads), bool)
    is_back[:n_zones] = True
    return frame, quads, is_back


frame, quads, is_back = scene()
mat = MatBaseline()
for _ in range(mat.steady_frames):
    mat.update(frame, quads, is_back)

assert mat.ready, "baseline never learned"
assert len(mat.zones) == int(is_back.sum()), f"learned {len(mat.zones)} zones, want {is_back.sum()}"

on_mat = mat.update(frame, quads, is_back)
assert on_mat[is_back].all(), "printed mat zones must be recognised as mat art"
assert not on_mat[~is_back].any(), "a real face-up card was subtracted as mat art"

# The same card, now the only thing detected, must still survive a later frame.
assert not mat.update(frame, quads[-1:], np.zeros(1, bool))[0], "real card subtracted on a later frame"

print(f"ok: {len(mat.zones)} zones learned from {int(is_back.sum())} card backs, "
      f"real face-up card kept")
