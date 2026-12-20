"""python test/face-down/test_mat_baseline.py  (needs recordings/live_20261208_000505_clean.mp4)

After learning the empty playmat, its printed card zones must be dropped even with the camera
moving, while a real card back placed on a zone must still be kept.
"""
import os
import sys

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from mat_baseline import MatBaseline, _order  # noqa: E402
from recognize import YOLO_CONF  # noqa: E402

det = YOLO("savedModels/detector_obb_round4.pt")
mat = MatBaseline()
cap = cv2.VideoCapture("recordings/live_20261208_000505_clean.mp4")
back = cv2.imread("card_backs/back_01.jpg")

n_back = n_dropped = n_placed = n_kept = 0
for i in range(30 * 30):
    frame = cap.read()[1]
    r = det(frame, conf=YOLO_CONF, verbose=False)[0]
    quads, cls = r.obb.xyxyxyxy.cpu().numpy(), r.obb.cls.cpu().numpy()
    on_mat = mat.update(frame, quads, cls == 1)
    if not mat.ready or mat.learning or i % 15:
        continue
    n_back += int((cls == 1).sum())
    n_dropped += int(on_mat[cls == 1].sum())
    for k in np.flatnonzero(on_mat)[:2]:
        h, w = back.shape[:2]
        M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), _order(quads[k]))
        size = frame.shape[1::-1]
        inside = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, size) > 0
        placed = frame.copy()
        placed[inside] = cv2.warpPerspective(back, M, size)[inside]
        # update() also returns all-False when registration fails, and pasting an opaque
        # back over a zone kills the ORB keypoints there. Prove the patch comparison
        # actually ran, or "kept" counts a homography failure as a pass.
        reg = mat.register(placed)
        assert reg[2] is not None, f"frame {i}: placed card back failed to register"
        n_placed += 1
        n_kept += not mat.update(placed, quads[k:k + 1], np.ones(1, bool), reg=reg)[0]

assert mat.ready and not mat.learning, "baseline never learned"
assert n_dropped >= 0.6 * n_back, (n_dropped, n_back)
assert n_placed >= 20 and n_kept == n_placed, (n_kept, n_placed)
print(f"ok: {n_dropped}/{n_back} mat card backs dropped, {n_kept}/{n_placed} placed real backs kept")
