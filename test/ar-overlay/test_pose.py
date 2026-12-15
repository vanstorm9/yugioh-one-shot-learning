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


def render(ref, R, t, background=None):
    """Card image placed in a frame under pose (R, t); returns frame and its true TL,TR,BR,BL."""
    q = cv2.projectPoints(ar.CARD_OBJ, R.as_rotvec(), t, K, None)[0].reshape(4, 2).astype(np.float32)
    h, w = ref.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    # Light table by default; a dark border on a dark mat hides the edge.
    frame = np.full((H, W, 3), 190, np.uint8) if background is None else background.copy()
    warped = cv2.warpPerspective(ref, cv2.getPerspectiveTransform(src, q), (W, H))
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), cv2.getPerspectiveTransform(src, q), (W, H))
    frame[mask > 0] = warped[mask > 0]
    return frame, q


def playmat(R, t):
    """The real failure case: a dark playmat whose printed zone outlines frame the card.

    Canny on this gives a weak card edge surrounded by strong printed rectangles, which is why
    corner refinement that hunts for one card-sized closed contour finds nothing usable.
    """
    frame = np.full((H, W, 3), 34, np.uint8)
    zone = np.float32([[-29.5, -43, 0], [29.5, -43, 0], [29.5, 43, 0], [-29.5, 43, 0]])
    for dx, dy in [(-70, 0), (70, 0), (0, -95), (0, 95), (-70, -95), (70, 95)]:
        pts = cv2.projectPoints(zone + [dx, dy, 0], R.as_rotvec(), t, K, None)[0]
        cv2.polylines(frame, [pts.reshape(-1, 1, 2).astype(np.int32)], True, (120, 70, 55), 2,
                      cv2.LINE_AA)
    return frame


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
        pose.observe_flip(ar.flip_margin(frame, pose.q, ref))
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
        pose.observe_flip(ar.flip_margin(frame, pose.q, ref))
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
        pose.observe_flip(ar.flip_margin(frame, pose.q, ref))
        err = np.degrees((pose.R * R.inv()).magnitude())
        assert err < 3, f"frame {i} (tilt {tilt}): rotation off by {err:.1f} deg"
    assert T is not None, "pose never became ready"


def test_model_stands_on_card_facing_name_bar(check_flip=True):
    # Model up must follow the card normal and its forward the card's top (name) edge, also upside down.
    ref = cv2.imread(REF[0])
    M = ar.model_to_card(np.float64([-1, 0, -1]), np.float64([1, 2, 1]))
    for turn in (0, 180):
        R = Rotation.from_euler("xyz", [30, -15, turn + 20], degrees=True)
        t = np.float64([0, 0, 300])
        pose = ar.CardPose(alpha=1.0)
        for _ in range(3):
            frame, q = render(ref, R, t)
            T = pose.update(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.boxPoints(cv2.minAreaRect(q)), K)
        if check_flip:
            pose.observe_flip(ar.flip_margin(frame, pose.q, ref))
        TM = pose.matrix() @ M
        up = TM[:3, 1] / np.linalg.norm(TM[:3, 1])
        normal = R.apply([0, 0, -1])
        assert np.degrees(np.arccos(up @ normal)) < 5, f"turn {turn}: model up is off the card normal"
        foot, ahead = TM @ [0, 0, 0, 1], TM @ [0, 0, 1, 1]
        uv = cv2.projectPoints(np.float64([foot[:3], ahead[:3]]), np.zeros(3), np.zeros(3), K, None)[0].reshape(2, 2)
        top_mid = (q[0] + q[1]) / 2
        fwd, want = uv[1] - uv[0], top_mid - uv[0]
        cos = fwd @ want / (np.linalg.norm(fwd) * np.linalg.norm(want))
        assert cos > 0.9, f"turn {turn}: model faces away from the name bar (cos {cos:.2f})"


def test_flip_decision_is_not_latched_by_one_bad_frame():
    # Regression: is_upside_down ran once per track and latched, so a single bad read left the
    # model facing backwards for the whole track (7 of 25 tracks in the 2026-12-14 recording).
    ref = cv2.imread(REF[0])
    R = Rotation.from_euler("xyz", [30, -12, 24], degrees=True)
    t = np.float64([0, 0, 420])
    frame, q = render(ref, R, t, background=playmat(R, t))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    obb = cv2.boxPoints(cv2.minAreaRect(q))
    pose = ar.CardPose(alpha=1.0)
    for _ in range(4):
        pose.update(gray, obb, K)
    # Frame 1 votes the wrong way (a blurred or half-occluded card reads either way), then the
    # card is seen clearly. The end state must follow the evidence, not the first vote.
    pose.observe_flip(+0.30)
    for _ in range(12):
        pose.observe_flip(ar.flip_margin(frame, pose.q, ref))
    up = pose.matrix()[:3, :3] @ [0, -1, 0]      # card "top" direction in camera coords
    want = R.apply([0, -1, 0])
    assert np.degrees(np.arccos(np.clip(up @ want, -1, 1))) < 20, \
        "flip vote stayed stuck on the bad first frame"


def test_a_steeply_tilted_card_is_not_read_a_quarter_turn_out():
    """Past ~47 deg of tilt a card projects landscape: 86 mm foreshortens below its 59 mm width.

    So the shorter edge on screen is the card's long one, and corner ordering by image geometry
    names the wrong pair of corners as its ends -- a quarter turn out, which no amount of tracking
    recovers. The printed art is what settles it, since read sideways it matches neither way round.
    """
    for tilt in (55, 64):
        base = Rotation.from_euler("xz", [tilt, 8], degrees=True)
        err = _turn_sequence(ar.CardPose(), [0.0] * 25, base=base, t=np.float64([0, 0, 420]))
        assert err < 20, f"card tilted {tilt} deg: model read {err:.0f} deg out"


def _turn_sequence(pose, thetas, skip=(), base=Rotation.from_euler("xz", [35, 10], degrees=True),
                   t=np.float64([0, 0, 520])):
    """Feed the card rendered at each in-plane angle; `skip` frames are occluded (no detection)."""
    ref, art = cv2.imread(REF[0]), ar.art_crop(REF[0])
    n_cam = -base.as_matrix()[:, 2]
    R = base
    for i, theta in enumerate(thetas):
        R = base * Rotation.from_euler("z", theta, degrees=True)
        if i in skip:
            continue
        frame, q = render(ref, R, t, background=playmat(R, t))
        frame = cv2.GaussianBlur(frame, (5, 5), 0)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if pose.update(gray, cv2.boxPoints(cv2.minAreaRect(q)), K, n_cam, art[0]) is None:
            continue
        pose.observe_flip(ar.flip_margin(frame, pose.q, art[0]))
    facing = pose.matrix()[:3, :3] @ np.float64([0, -1, 0])
    return _angle(facing, R.apply([0, -1, 0]))


def test_model_follows_a_card_turned_180_on_the_table():
    """Turn the card round and its model must turn with it, however the turn is seen.

    The two ways this broke: a fast turn landed on a 90 deg corner order, which no later check can
    even see; and a turn made by hand -- the card occluded, then back the other way round -- left
    the model backwards, because overturning the earlier decision meant first cancelling all the
    evidence behind it.
    """
    for frames in (30, 6, 1):
        thetas = [0.0] * 8 + [180.0 * (k + 1) / frames for k in range(frames)] + [180.0] * 12
        err = _turn_sequence(ar.CardPose(), thetas)
        assert err < 20, f"turn over {frames} frame(s): model ended {err:.0f} deg out"
    # Turned by hand: six frames with no usable detection, then the card is round the other way.
    thetas = [0.0] * 8 + [180.0] * 12
    err = _turn_sequence(ar.CardPose(), thetas, skip=range(8, 14))
    assert err < 20, f"hand turn: model ended {err:.0f} deg out"


def test_a_still_card_is_not_turned_by_the_watching_flip_vote():
    """The guard on the above: watching every frame must not make a settled card thrash.

    An earlier running vote did exactly that, flipping back and forth on noisy margins.
    """
    pose = ar.CardPose()
    err = _turn_sequence(pose, [0.0] * 40)
    assert err < 20, f"still card drifted to {err:.0f} deg out"
    assert pose.since_flip >= 30, \
        f"a still card was turned {pose.since_flip} frames ago; the vote is thrashing"


def _angle(a, b):
    a, b = np.float64(a), np.float64(b)
    cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def _mat_homography(R_cur, t_cur, R_ref, t_ref):
    """(homography to the mat reference view, mat points in this frame) as MatBaseline would give."""
    pts = np.float32([[-150, -150, 0], [150, -150, 0], [150, 150, 0], [-150, 150, 0],
                      [0, 80, 0], [-60, 20, 0]])
    a = cv2.projectPoints(pts, R_cur.as_rotvec(), t_cur, K, None)[0].reshape(-1, 2)
    b = cv2.projectPoints(pts, R_ref.as_rotvec(), t_ref, K, None)[0].reshape(-1, 2)
    return cv2.findHomography(a, b, 0)[0], a


def test_plane_is_held_through_a_registration_dropout():
    """Mat registration drops out constantly; the plane must not drop out with it.

    On the reference recording it failed on a third of frames, in runs of up to 6 s, and because
    every card shares the one plane, gating the overlay on it made all the models vanish at once.
    Holding costs little: the plane drifts only ~2.4 deg over 6 s (see EXPERIMENTS.md).
    """
    R_ref, t_ref = Rotation.from_euler("x", 35, degrees=True), np.float64([0, 0, 520])
    plane = ar.MatPlane(hold_frames=30, min_cands=8)
    for i in range(1, 41):
        R_cur = Rotation.from_euler("xz", [35 + 0.25 * i, 0.1 * i], degrees=True)
        t_cur = np.float64([0.4 * i, 0, 520])
        Hm, on_mat = _mat_homography(R_cur, t_cur, R_ref, t_ref)
        plane.observe(Hm, K, on_mat)
    truth = -R_cur.as_matrix()[:, 2]            # out of the mat, back towards the camera
    assert plane.normal is not None, "no plane from a clean run of homographies"
    assert plane.normal[2] < 0, "plane normal must face the camera, or models render underground"
    assert _angle(plane.normal, truth) < 10, f"plane off by {_angle(plane.normal, truth):.1f} deg"

    for _ in range(25):                         # registration stops, camera keeps rolling
        plane.observe(None, None)
    assert plane.normal is not None, "plane dropped as soon as the mat stopped registering"
    assert _angle(plane.normal, truth) < 15

    for _ in range(30):                         # but a very stale plane is worse than none
        plane.observe(None, None)
    assert plane.normal is None, "a plane held this long is stale and should be given up"


def test_plane_supplies_the_tilt_an_obb_cannot():
    """A detected quad is a rectangle, so it cannot say how the card is tilted; the mat can.

    On a sharp synthetic frame IPPE happens to pick the right one of its two solutions, so the
    blur is the point: it is what makes the choice noise-driven, and it is what the real frames
    have. The wrong solution lands ~2x the tilt away, which is the error seen in the field.
    """
    R = Rotation.from_euler("xz", [35, 12], degrees=True)
    t = np.float64([0, 0, 520])
    frame, q = render(cv2.imread(REF[0]), R, t, background=playmat(R, t))
    frame = cv2.GaussianBlur(frame, (5, 5), 0)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    obb = cv2.boxPoints(cv2.minAreaRect(q))     # what the detector actually emits
    n_cam = -R.as_matrix()[:, 2]
    free, on_plane = ar.CardPose(alpha=1.0), ar.CardPose(alpha=1.0)
    for _ in range(5):
        free.update(gray, obb, K)
        on_plane.update(gray, obb, K, n_cam)
    # The direction a model stands in, against the way the mat really faces.
    err = {k: _angle(-p.matrix()[:3, :3] @ [0, 0, 1], n_cam) for k, p in
           (("free", free), ("plane", on_plane))}
    assert err["plane"] < 5, f"plane pose stands {err['plane']:.1f} deg off the mat"
    assert err["free"] > 30, \
        f"this is no longer a case the plane has to fix (free {err['free']:.1f} deg)"


if __name__ == "__main__":
    assert REF, "card database not present"
    for turn in (0, 180):
        test_pose_tracks_tilted_card_without_flipping(turn)
    test_fresh_pose_close_and_steeply_tilted()
    test_bad_first_estimate_is_not_locked_in()
    test_model_stands_on_card_facing_name_bar()
    test_flip_decision_is_not_latched_by_one_bad_frame()
    test_plane_is_held_through_a_registration_dropout()
    test_plane_supplies_the_tilt_an_obb_cannot()
    test_model_follows_a_card_turned_180_on_the_table()
    test_a_still_card_is_not_turned_by_the_watching_flip_vote()
    test_a_steeply_tilted_card_is_not_read_a_quarter_turn_out()
    print("ok")
