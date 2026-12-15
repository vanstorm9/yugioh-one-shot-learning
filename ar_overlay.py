"""Card pose (IPPE + temporal smoothing) and a monster overlay standing on a recognised card.

Card frame: origin at the card centre, x right, y down the card, z into the card, millimetres.
3D models stand on the card (up = -z, facing the name bar = -y); the 2D art floats in front of it.
"""

import os

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

CARD_W, CARD_H = 59.0, 86.0
CARD_OBJ = np.float32([[-CARD_W / 2, -CARD_H / 2, 0], [CARD_W / 2, -CARD_H / 2, 0],
                       [CARD_W / 2, CARD_H / 2, 0], [-CARD_W / 2, CARD_H / 2, 0]])
# Art window of a standard (non-pendulum) card as fractions of the card image.
ART_BOX = (0.119, 0.181, 0.881, 0.704)
MODEL_DIR = "ar_models"


def intrinsics(w, h, hfov_deg=70.0):
    f = (w / 2) / np.tan(np.radians(hfov_deg) / 2)
    return np.float64([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])


def _portrait_order(quad):
    """Clockwise corners with q[0]->q[1] a short edge, i.e. TL,TR,BR,BL up to a 180 deg turn."""
    q = np.float32(quad)
    x, y = q[:, 0], q[:, 1]
    if np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) < 0:
        q = q[::-1]
    if np.linalg.norm(q[0] - q[1]) > np.linalg.norm(q[1] - q[2]):
        q = np.roll(q, -1, axis=0)
    return q


def _fit_sides(contour, poly):
    """Intersect lines fitted to each side's contour points: sub-pixel, ignores rounded corners."""
    pts = contour.reshape(-1, 2).astype(np.float32)
    lines = []
    for i in range(4):
        a, b = poly[i], poly[(i + 1) % 4]
        ab = b - a
        u = ((pts - a) @ ab) / (ab @ ab)
        rel = pts - a
        dist = np.abs(ab[0] * rel[:, 1] - ab[1] * rel[:, 0]) / np.linalg.norm(ab)
        side = pts[(u > 0.15) & (u < 0.85) & (dist < 0.05 * np.linalg.norm(ab))]
        if len(side) < 5:
            return None
        vx, vy, x, y = cv2.fitLine(side, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append(np.cross([x, y, 1.0], [x + vx, y + vy, 1.0]))
    out = []
    for i in range(4):
        p = np.cross(lines[i - 1], lines[i])
        if abs(p[2]) < 1e-9:
            return None
        out.append(p[:2] / p[2])
    return np.float32(out)


def refine_corners(gray, q):
    """Snap OBB corners to the card's true (perspective) corners; returns q unchanged on failure.

    Only fires on a clean card-sized contour, which on a real board is about one detection in 30:
    a sleeved card on a printed mat gives a broken outline with the sleeve's edge outside it and
    the art border inside. Attempts to force a fit there (brightness-step and first-strong-gradient
    searches along each side) measured *worse* on real frames than leaving the rectangle alone:
    a confidently wrong perspective sends the pose further off than an honestly ambiguous one.
    See EXPERIMENTS.md, 2026-12-15.
    """
    side = np.linalg.norm(q[0] - q[1])
    x0, y0 = np.maximum(q.min(0) - 0.1 * side, 0).astype(int)
    x1, y1 = np.minimum(q.max(0) + 0.1 * side, gray.shape[::-1]).astype(int)
    roi = gray[y0:y1, x0:x1]
    if roi.size == 0:
        return q
    k = min(1.0, 240 / side)
    roi = cv2.resize(roi, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else roi
    edges = cv2.morphologyEx(cv2.Canny(cv2.GaussianBlur(roi, (5, 5), 0), 40, 120), cv2.MORPH_CLOSE, None)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    area = cv2.contourArea(q) * k * k
    best = None
    for c in contours:
        if not 0.7 * area < cv2.contourArea(c) < 1.3 * area:
            continue
        poly = cv2.approxPolyDP(c, 0.03 * cv2.arcLength(c, True), True)
        if len(poly) == 4 and cv2.isContourConvex(poly):
            best = _fit_sides(c, poly.reshape(4, 2).astype(np.float32))
            if best is not None:
                best = best / k + (x0, y0)
                break
    if best is None:
        return q
    d = np.linalg.norm(q[:, None] - best[None], axis=2)
    idx = d.argmin(1)
    if len(set(idx)) < 4 or d[range(4), idx].max() > 0.4 * side:
        return q
    return best[idx].astype(np.float32)


def _ncc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))


_CROP = np.float32([[0, 0], [64, 0], [64, 92], [0, 92]])


def art_match(gray, q, ref_gray):
    """(upright, turned) correlation of the card under q against its reference art.

    Both are low when q names the wrong pair of corners as the card's ends: a card's art is
    portrait, so read a quarter turn out it matches neither way round.
    """
    crop = cv2.warpPerspective(gray, cv2.getPerspectiveTransform(np.float32(q), _CROP), (64, 92))
    a = crop.astype(np.float32)
    return _ncc(a, ref_gray), _ncc(a, ref_gray[::-1, ::-1])


def _ref_gray(ref_bgr):
    return cv2.cvtColor(cv2.resize(ref_bgr, (64, 92)), cv2.COLOR_BGR2GRAY).astype(np.float32)


def flip_margin(frame, q, ref_bgr):
    """How much better the card under q matches its reference turned 180 deg: >0 means upside down.

    The margin, not just its sign, is what callers need: one blurred frame gives a near-zero
    margin either way, and acting on that sign alone is how a model ends up facing backwards.
    """
    up, turned = art_match(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), q, _ref_gray(ref_bgr))
    return turned - up


def plane_basis(n_cam):
    """Right-handed (x0, y0, z) with z into the mat, from a normal pointing back at the camera."""
    z = -np.float64(n_cam) / np.linalg.norm(n_cam)
    tmp = np.float64([0, 0, 1]) if abs(z[2]) < 0.9 else np.float64([1, 0, 0])
    x0 = np.cross(tmp, z)
    x0 /= np.linalg.norm(x0)
    y0 = np.cross(z, x0)            # so that x0 x y0 = z
    return x0, y0, z


def pose_on_plane(q, K, n_cam, d=1000.0):
    """(Rotation, t) for a card lying on the mat plane, or None. q must already be corner-ordered.

    A detected quad is a rotated rectangle, so it carries no perspective and cannot say how the
    card is tilted -- IPPE's two solutions differ by twice the tilt and are picked between by
    corner noise. The mat supplies those two dof instead, and the quad is left to say only where
    the card sits and how it is turned (3 dof). `d` is any positive distance; the fitted scale
    replaces it, so its value does not matter.
    """
    x0, y0, z = plane_basis(n_cam)
    p0 = -d * np.float64(n_cam) / np.linalg.norm(n_cam)
    H = K @ np.stack([x0, y0, p0], axis=1)
    Q = cv2.perspectiveTransform(np.float64(q).reshape(1, 4, 2), np.linalg.inv(H))[0]
    src = np.float64(CARD_OBJ[:, :2])
    mu_s, mu_q = src.mean(0), Q.mean(0)
    U, S, Vt = np.linalg.svd((Q - mu_q).T @ (src - mu_s))
    D = np.diag([1.0, np.linalg.det(U @ Vt)])           # a reflection would mirror the card
    rot = U @ D @ Vt                                    # card (u, v) -> plane (a, b)
    s = float((S * np.diag(D)).sum() / ((src - mu_s) ** 2).sum())
    if not np.isfinite(s) or s <= 1e-9:
        return None
    R = np.stack([rot[0, 0] * x0 + rot[1, 0] * y0,
                  rot[0, 1] * x0 + rot[1, 1] * y0, z], axis=1)
    return Rotation.from_matrix(R), (p0 + mu_q[0] * x0 + mu_q[1] * y0) / s


class MatPlane:
    """The playmat's plane normal in camera coordinates, from the mat registration homography.

    Decomposing a single frame's homography is far too noisy to use as it stands (the normal moves
    p50 19.6 and up to 137 deg between neighbouring frames, because frames near the reference view
    have no parallax). The mat is rigid, so instead one normal in the reference view is pooled from
    every frame and transported back into each frame, which is stable to p50 1.45 deg.

    Pooling alone is not enough to pick the right normal, though: a homography's four solutions
    include decoys just as steady frame to frame as the true one, so they form rival clusters of
    similar size (the true one won by only 9.4% to 7.4% on the reference recording -- near enough
    a coin flip). The card corners settle it, by ruling out the solutions that are not physically
    possible for points known to lie on the mat; that takes the margin to 13.7% against 7.0%.

    The result is then smoothed and held through registration dropouts. Both matter: dropouts are
    common and long (a third of frames in the reference recording, in runs of up to 6 s) and
    rendering nothing on those frames makes every model vanish at once, while the per-frame normal
    still jumps p90 8.9 deg, which shows up as orientation flicker. Holding is nearly free because
    the plane drifts only ~2.4 deg over 6 s in camera coordinates (see EXPERIMENTS.md).
    """

    def __init__(self, hold_frames=300, window=9, mode_deg=10.0, min_cands=40,
                 refresh=30, max_cands=4000):
        self.hold_frames, self.window, self.refresh = hold_frames, window, refresh
        self.cos_mode, self.min_cands, self.max_cands = np.cos(np.radians(mode_deg)), min_cands, max_cands
        self._cands = []        # (R, n, n_ref candidate) from each registered frame
        self._recent = []       # transported normals of the last few registered frames
        self._seen = 0
        self._n_ref = None
        self._n = None
        self._age = None

    def observe(self, H, K, pts=None):
        """Feed one frame's mat homography, its intrinsics, and points lying on the mat.

        `pts` are pixel coordinates in the same frame the homography was fitted in -- the detected
        card corners, since a card on the mat is on the plane. They decide which of the
        decomposition's four solutions are physically possible, which pooling on its own cannot:
        the decoys are just as steady frame to frame as the true solution.
        """
        if self._age is not None:
            self._age += 1
        if H is None:
            return
        H = np.float64(H)
        Rs, ns = cv2.decomposeHomographyMat(H, K)[1:4:2]
        keep = range(len(Rs))
        if pts is not None and len(pts) >= 4:
            Ki = np.linalg.inv(K)
            p = np.float64(pts).reshape(-1, 1, 2)
            before = cv2.perspectiveTransform(p, Ki).astype(np.float32)
            after = cv2.perspectiveTransform(cv2.perspectiveTransform(p, H), Ki).astype(np.float32)
            sols = cv2.filterHomographyDecompByVisibleRefpoints(np.array(Rs), np.array(ns),
                                                                before, after)
            keep = [] if sols is None else [int(v) for v in np.ravel(sols)]
        frame = []
        for j in keep:
            n = np.float64(ns[j]).ravel()
            n /= np.linalg.norm(n)
            n *= -np.sign(n[2] + 1e-12)     # OpenCV points it into the scene; face the camera
            nr = np.float64(Rs[j]) @ n
            frame.append((np.float64(Rs[j]), n, nr * -np.sign(nr[2] + 1e-12)))
        if not frame:
            return
        self._cands.extend(frame)
        del self._cands[:-self.max_cands]
        self._seen += 1
        if len(self._cands) < self.min_cands:
            return
        # The reference normal is the direction most of the candidates agree on. It is recomputed
        # as evidence arrives, because an estimate pooled from only the first frames can be the
        # mirror of the right one, and keeping that for the session puts every model ~38 deg out.
        if self._n_ref is None or self._seen % self.refresh == 0:
            refs = np.array([c[2] for c in self._cands])
            seed = refs[(refs @ refs.T > self.cos_mode).sum(1).argmax()]
            self._n_ref = refs[refs @ seed > self.cos_mode].mean(0)
            self._n_ref /= np.linalg.norm(self._n_ref)
        # Of this frame's solutions, trust the one whose own normal agrees with the pooled one.
        def _transported(c):
            R, n, _ = c
            cur = R.T @ self._n_ref
            cur /= np.linalg.norm(cur)
            return abs(n @ cur), cur

        cur = max((_transported(c) for c in frame), key=lambda s: s[0])[1]
        cur *= -np.sign(cur[2] + 1e-12)     # the mat always faces the camera, never away
        # A median over a short window, not a running average: 2.5% of frames still transport to a
        # normal tens of degrees out, and a median ignores those outright, where an average has to
        # be clamped against them -- and a clamp cannot tell a bad frame from a revised reference
        # normal, so it makes a wrong estimate self-sustaining. A median simply forgets.
        self._recent.append(cur)
        del self._recent[:-self.window]
        med = np.median(np.array(self._recent), axis=0)
        self._n = med / np.linalg.norm(med)
        self._age = 0

    @property
    def normal(self):
        """The current plane normal, held for a while after registration stops, or None."""
        if self._n is None or self._age is None or self._age > self.hold_frames:
            return None
        return self._n


def solve_pose(q, K, prev_R=None):
    """IPPE pose of the card; of the two planar solutions keep the one nearest prev_R."""
    n, rvecs, tvecs, errs = cv2.solvePnPGeneric(CARD_OBJ, q.reshape(4, 1, 2), K, None,
                                                flags=cv2.SOLVEPNP_IPPE)
    sols = [(Rotation.from_rotvec(r.ravel()), t.ravel(), float(e))
            for r, t, e in zip(rvecs, tvecs, np.ravel(errs)) if t.ravel()[2] > 0]
    if not sols:
        return None
    if prev_R is None:
        return min(sols, key=lambda s: s[2])
    return min(sols, key=lambda s: (s[0] * prev_R.inv()).magnitude())


class CardPose:
    """Per-track pose state: corner ordering, upright flag and smoothed rotation/translation.

    update() returns None until `confirm` consecutive raw poses agree within `agree_deg`,
    so a bad first estimate is never shown or used as the anchor for later frames.
    """

    def __init__(self, alpha=0.5, confirm=3, agree_deg=5.0, flip_revisit=0.15,
                 flip_weight=0.3, flip_gap=4, art_slack=0.08):
        self.alpha, self.confirm, self.agree = alpha, confirm, np.radians(agree_deg)
        self.flip_revisit, self.flip_weight, self.flip_gap = flip_revisit, flip_weight, flip_gap
        self.art_slack = art_slack
        self.q = None
        self.R = None
        self.t = None
        self.raw_R = None
        self.n_agree = 0
        self.flip_score = 0.0
        self.flip_decided = False
        self.since_flip = 0

    def update(self, frame_gray, quad, K, n_cam=None, ref_bgr=None):
        q = refine_corners(frame_gray, _portrait_order(quad))
        rolls = [np.roll(q, k, axis=0) for k in range(4)]
        ready = self.n_agree >= self.confirm
        if ready:
            # Which pair of corners are the card's ends is settled by its printed art, and only the
            # 180 deg turn within that pair is left to continuity. Continuity alone cannot do it:
            # during a fast turn the nearest order can be a quarter turn out, which leaves the
            # model sideways for good. Nor can geometry -- four corners and a 59x86 rectangle fit
            # exactly either way round -- and `_portrait_order` cannot either, since past ~47 deg
            # of tilt a card projects landscape and its long edge is the shorter one on screen.
            cand = rolls
            if ref_bgr is not None:
                fit = [max(art_match(frame_gray, c, _ref_gray(ref_bgr))) for c in rolls]
                cand = [c for c, f in zip(rolls, fit) if f >= max(fit) - self.art_slack] or rolls
            q = min(cand, key=lambda c: np.linalg.norm(c - self.q))
        else:
            # Tilted ~45 deg a card looks square, so its short edge is no clue to its top: keep the
            # order whose 59x86 pose reprojects best (the 180 deg turn is settled by the flip vote).
            fits = [(sol[2], c) for c in rolls[:2] if (sol := solve_pose(c, K)) is not None]
            if fits:
                q = min(fits, key=lambda f: f[0])[1]
            if self.q is not None and (np.linalg.norm(np.roll(q, 2, axis=0) - self.q)
                                       < np.linalg.norm(q - self.q)):
                q = np.roll(q, 2, axis=0)
        self.q = q
        sol = solve_pose(q, K, self.R if ready else None)
        if sol is None:
            return None
        R, t, _ = sol
        if n_cam is not None:
            # The quad still chose the corner order above (which edge is the card's top); the mat
            # decides the tilt, which the quad cannot.
            on_plane = pose_on_plane(q, K, n_cam)
            if on_plane is not None:
                R, t = on_plane
        if not ready:
            agrees = self.raw_R is not None and (R * self.raw_R.inv()).magnitude() < self.agree
            self.n_agree = self.n_agree + 1 if agrees else 1
            self.raw_R = R
            self.R, self.t = R, t
            return self.matrix() if self.n_agree >= self.confirm else None
        else:
            pair = Rotation.concatenate([self.R, R])
            self.R = Slerp([0, 1], pair)(self.alpha)
            self.t = (1 - self.alpha) * self.t + self.alpha * t
        return self.matrix()

    def observe_flip(self, margin):
        """Add one frame of flip_margin() evidence, and turn the card when it says to.

        Decides on the first usable frame, then keeps watching, so that turning a card over on the
        table turns its model too. The evidence is a decayed mean rather than a running sum over a
        fixed window: a sum has to be dragged all the way back through the evidence that supported
        the old decision before it can overturn it, and resetting it at the window boundary throws
        away a real turn's evidence part-read. A decayed mean simply forgets the stale frames, so a
        sustained margin flips within a few frames, while noise -- which averages near zero -- does
        not. `flip_gap` then stops it thrashing back and forth (see EXPERIMENTS.md).
        """
        if self.R is None:
            return
        self.since_flip += 1
        w = self.flip_weight
        self.flip_score = (1 - w) * self.flip_score + w * float(margin)
        if not self.flip_decided:
            # Decide on the first usable frame, as the old one-shot check did: waiting leaves a
            # new card briefly backwards, and the margin is no more trustworthy averaged than
            # alone -- on real frames it is biased per card, not just noisy.
            if self.flip_score > 0:
                self.flip()
            self.flip_decided = True
            self.flip_score = 0.0
            return
        if self.flip_score > self.flip_revisit and self.since_flip >= self.flip_gap:
            self.flip()

    def flip(self):
        """Turn the card's notion of top by 180 deg (corner order and pose)."""
        self.flip_score, self.since_flip = 0.0, 0
        self.q = np.roll(self.q, 2, axis=0)
        turn = Rotation.from_euler("z", 180, degrees=True)
        self.R = self.R * turn
        if self.raw_R is not None:
            self.raw_R = self.raw_R * turn

    def matrix(self):
        T = np.eye(4)
        T[:3, :3] = self.R.as_matrix()
        T[:3, 3] = self.t
        return T


_art_cache = {}


def art_crop(ref_path):
    if ref_path not in _art_cache:
        img = cv2.imread(ref_path)
        if img is None:
            _art_cache[ref_path] = None
        else:
            h, w = img.shape[:2]
            x0, y0, x1, y1 = ART_BOX
            _art_cache[ref_path] = (img, img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)])
    return _art_cache[ref_path]


def draw_cutout(frame, art, T, K):
    """Warp the art onto a panel floating 20 mm in front of the card's art box."""
    ax0, ay0, ax1, ay1 = ((np.float32(ART_BOX) - 0.5) * 1.1 * [CARD_W, CARD_H, CARD_W, CARD_H])
    plane = np.float32([[ax0, ay0, -20], [ax1, ay0, -20], [ax1, ay1, -20], [ax0, ay1, -20]])
    rvec = cv2.Rodrigues(T[:3, :3])[0]
    pts, _ = cv2.projectPoints(plane, rvec, T[:3, 3], K, None)
    pts = pts.reshape(4, 2).astype(np.float32)
    x0, y0 = np.floor(pts.min(0)).astype(int)
    x1, y1 = np.ceil(pts.max(0)).astype(int)
    fx0, fy0 = max(x0, 0), max(y0, 0)
    fx1, fy1 = min(x1, frame.shape[1]), min(y1, frame.shape[0])
    if fx1 <= fx0 or fy1 <= fy0:
        return
    ah, aw = art.shape[:2]
    src = np.float32([[0, 0], [aw, 0], [aw, ah], [0, ah]])
    H = cv2.getPerspectiveTransform(src, (pts - (fx0, fy0)).astype(np.float32))
    roi = frame[fy0:fy1, fx0:fx1]
    cv2.warpPerspective(art, H, (fx1 - fx0, fy1 - fy0), dst=roi, borderMode=cv2.BORDER_TRANSPARENT)
    cv2.polylines(frame, [pts.astype(np.int32).reshape(-1, 1, 2)], True, (255, 255, 255), 2,
                  cv2.LINE_AA)


def model_path(card_name):
    """ar_models/<passcode>.glb for a 'Name-0-passcode' class, if present."""
    passcode = os.path.basename(card_name).rsplit("-", 1)[-1]
    p = os.path.join(MODEL_DIR, f"{passcode}.glb")
    return p if os.path.exists(p) else None


_VS = """
#version 330
uniform mat4 mvp;
uniform mat3 nrm;
in vec3 pos; in vec3 normal; in vec2 uv;
out vec3 v_n; out vec2 v_uv;
void main() { gl_Position = mvp * vec4(pos, 1.0); v_n = nrm * normal; v_uv = uv; }
"""
_FS = """
#version 330
uniform sampler2D tex; uniform vec4 base; uniform bool textured;
in vec3 v_n; in vec2 v_uv; out vec4 color;
void main() {
    vec4 c = textured ? texture(tex, v_uv) * base : base;
    float light = 0.45 + 0.55 * abs(normalize(v_n).z);
    color = vec4(c.rgb * light, 1.0);
}
"""


def model_to_card(lo, hi):
    """4x4 from glTF model coords (bounds lo..hi) to card coords: standing on the art box, +Y out of
    the card face, +Z (glTF forward) toward the name bar, scaled to fit the card.

    Sizing by height instead, to stop a wide model coming out squat, was tried and reverted: it
    doubled every model's linear size, which swamped the board and halved the frame rate (the GL
    readback scales with the projected bounding box). A model that reads as the wrong shape, like
    Monster Reborn's flat ankh, is a property of that .glb, not of the scale rule.
    """
    size = np.float64(hi) - lo
    s = min(1.2 * CARD_H / size[1], CARD_W / size[0], CARD_H / size[2])
    # Columns are where glTF X, Y, Z land: Y -> out of the face (-z), Z -> card top (-y), X = Y x Z.
    axes = np.float64([[-1, 0, 0], [0, 0, -1], [0, -1, 0]])
    feet = np.float64([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])
    art_y = ((ART_BOX[1] + ART_BOX[3]) / 2 - 0.5) * CARD_H
    M = np.eye(4)
    M[:3, :3] = s * axes
    M[:3, 3] = np.float64([0, art_y, 0]) - s * axes @ feet
    return M


class ModelRenderer:
    """Offscreen moderngl renderer for ar_models/*.glb; create and call it on one thread only."""

    def __init__(self, w, h, K, near=10.0, far=5000.0):
        import moderngl
        self.moderngl = moderngl
        self.w, self.h, self.K = w, h, K
        self.ctx = moderngl.create_standalone_context(require=330)
        self.fbo = self.ctx.simple_framebuffer((w, h), components=4)
        self.prog = self.ctx.program(vertex_shader=_VS, fragment_shader=_FS)
        self.models = {}
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        # OpenCV camera coordinates (x right, y down, z forward) straight to GL clip space.
        self.P = np.float64([[2 * fx / w, 0, 2 * cx / w - 1, 0],
                             [0, -2 * fy / h, 1 - 2 * cy / h, 0],
                             [0, 0, (far + near) / (far - near), -2 * far * near / (far - near)],
                             [0, 0, 1, 0]])

    def _load(self, path):
        import trimesh
        meshes = trimesh.load(path, force="scene").dump()
        lo = np.min([m.bounds[0] for m in meshes], axis=0)
        hi = np.max([m.bounds[1] for m in meshes], axis=0)
        M = model_to_card(lo, hi)
        axes = M[:3, :3] / np.linalg.norm(M[:3, 0])
        parts = []
        for m in meshes:
            v = m.vertices @ M[:3, :3].T + M[:3, 3]
            nrm = m.vertex_normals @ axes.T
            vis, tex, base = m.visual, None, (0.8, 0.8, 0.8, 1.0)
            uv = getattr(vis, "uv", None)
            mat = getattr(vis, "material", None)
            if mat is not None:
                if getattr(mat, "baseColorFactor", None) is not None:
                    base = tuple(np.asarray(mat.baseColorFactor, np.float64).ravel()[:4] / 255.0
                                 if np.max(mat.baseColorFactor) > 1 else mat.baseColorFactor)
                img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
                if img is not None and uv is not None:
                    img = img.convert("RGBA")
                    tex = self.ctx.texture(img.size, 4, img.tobytes())
                    tex.build_mipmaps()
            if uv is None or tex is None:
                uv = np.zeros((len(v), 2))
            data = np.hstack([v, nrm, np.c_[uv[:, 0], 1 - uv[:, 1]]]).astype("f4")
            vbo = self.ctx.buffer(data.tobytes())
            ibo = self.ctx.buffer(m.faces.astype("i4").tobytes())
            vao = self.ctx.vertex_array(self.prog, [(vbo, "3f 3f 2f", "pos", "normal", "uv")], ibo)
            parts.append((vao, tex, base))
        box = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        return parts, box @ M[:3, :3].T + M[:3, 3]

    def draw(self, frame, path, T):
        if path not in self.models:
            self.models[path] = self._load(path)
        parts, bbox = self.models[path]
        rvec = cv2.Rodrigues(T[:3, :3])[0]
        pts = cv2.projectPoints(bbox, rvec, T[:3, 3], self.K, None)[0].reshape(-1, 2)
        x0, y0 = np.maximum(np.floor(pts.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(pts.max(0)).astype(int), (self.w, self.h))
        if x1 <= x0 or y1 <= y0:
            return
        self.fbo.use()
        self.fbo.clear(0, 0, 0, 0, depth=1.0)
        self.ctx.enable(self.moderngl.DEPTH_TEST)
        self.prog["mvp"].write((self.P @ T).T.astype("f4").tobytes())
        self.prog["nrm"].write(T[:3, :3].T.astype("f4").tobytes())
        for vao, tex, base in parts:
            self.prog["base"].value = tuple(float(b) for b in base)
            self.prog["textured"].value = tex is not None
            if tex is not None:
                tex.use(0)
            vao.render()
        # GL rows run bottom-up; projection put pixel row 0 at the top of the buffer.
        raw = self.fbo.read(viewport=(x0, self.h - y1, x1 - x0, y1 - y0), components=4)
        rgba = np.frombuffer(raw, np.uint8).reshape(y1 - y0, x1 - x0, 4)[::-1]
        roi = frame[y0:y1, x0:x1]
        hit = rgba[..., 3] > 0
        roi[hit] = rgba[..., 2::-1][hit]
