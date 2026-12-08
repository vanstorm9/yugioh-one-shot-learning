"""python test/ar-overlay/test_pose.py  (needs cardDatabaseFull/)"""
import glob
import os
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, ROOT)
import ar_overlay as ar  # noqa: E402

REF = sorted(glob.glob(os.path.join(ROOT, "cardDatabaseFull", "Dark-Magician-0-46986414", "*.jpg")))
W, H = 1280, 720
K = ar.intrinsics(W, H)


def render(ref, R, t):
    """Card image placed in a grey frame under pose (R, t); returns frame and its true TL,TR,BR,BL."""
    q = cv2.projectPoints(ar.CARD_OBJ, R.as_rotvec(), t, K, None)[0].reshape(4, 2).astype(np.float32)
    h, w = ref.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    frame = np.full((H, W, 3), 190, np.uint8)  # light table; a dark border on a dark mat hides the edge
    warped = cv2.warpPerspective(ref, cv2.getPerspectiveTransform(src, q), (W, H))
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), cv2.getPerspectiveTransform(src, q), (W, H))
    frame[mask > 0] = warped[mask > 0]
    return frame, q


def test_pose_tracks_tilted_card_without_flipping(turn):
    ref = cv2.imread(REF[0])
    pose = ar.CardPose(alpha=1.0)
    for i in range(8):
        R = Rotation.from_euler("xyz", [25 + 2 * i, 10, turn + 5 * i], degrees=True)
        t = np.float64([10, -5, 400])
        frame, q = render(ref, R, t)
        # YOLO gives a rotated rectangle, not the perspective quad, and starts on any corner.
        obb = np.roll(cv2.boxPoints(cv2.minAreaRect(q)), i % 4, axis=0)
        pose.update(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), obb, K)
        if not pose.flip_checked:
            if ar.is_upside_down(frame, pose.q, ref):
                pose.flip()
            pose.flip_checked = True
        err = (pose.R * R.inv()).magnitude()
        assert np.degrees(err) < 3, f"frame {i}: rotation off by {np.degrees(err):.1f} deg"
        assert np.linalg.norm(pose.t - t) < 10


def test_fresh_pose_close_and_steeply_tilted():
    # Tilted ~45 deg the card's outline is near-square, so "short edge = top" alone mis-orders it.
    ref = cv2.imread(REF[0])
    for i in range(12):
        R = Rotation.from_euler("xyz", [20 + 3 * i, -10, 4 * i], degrees=True)
        t = np.float64([0, 0, 200])
        frame, q = render(ref, R, t)
        pose = ar.CardPose(alpha=1.0)
        pose.update(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.boxPoints(cv2.minAreaRect(q)), K)
        if ar.is_upside_down(frame, pose.q, ref):
            pose.flip()
        err = np.degrees((pose.R * R.inv()).magnitude())
        assert err < 3, f"tilt {20 + 3 * i} deg: rotation off by {err:.1f} deg"


def test_bad_first_estimate_is_not_locked_in():
    # A fresh pose at ~58 deg tilt close up comes out wrong; later, easier frames must not inherit it.
    ref = cv2.imread(REF[0])
    pose = ar.CardPose(alpha=1.0)
    tilts = [58] + [40 - i for i in range(6)]
    for i, tilt in enumerate(tilts):
        R = Rotation.from_euler("xyz", [tilt, -10, 52], degrees=True)
        frame, q = render(ref, R, np.float64([0, 0, 200]))
        T = pose.update(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.boxPoints(cv2.minAreaRect(q)), K)
        if T is None:
            continue
        if not pose.flip_checked:
            if ar.is_upside_down(frame, pose.q, ref):
                pose.flip()
            pose.flip_checked = True
        err = np.degrees((pose.R * R.inv()).magnitude())
        assert err < 3, f"frame {i} (tilt {tilt}): rotation off by {err:.1f} deg"
    assert T is not None, "pose never became ready"


if __name__ == "__main__":
    assert REF, "card database not present"
    for turn in (0, 180):
        test_pose_tracks_tilted_card_without_flipping(turn)
    test_fresh_pose_close_and_steeply_tilted()
    test_bad_first_estimate_is_not_locked_in()
    print("ok")
