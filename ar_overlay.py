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


def flip_margin(frame, q, ref_bgr):
    """How much better the card under q matches its reference turned 180 deg: >0 means upside down.

    The margin, not just its sign, is what callers need: one blurred frame gives a near-zero
    margin either way, and acting on that sign alone is how a model ends up facing backwards.
    """
    dst = np.float32([[0, 0], [64, 0], [64, 92], [0, 92]])
    crop = cv2.warpPerspective(frame, cv2.getPerspectiveTransform(q, dst), (64, 92))
    a = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    b = cv2.cvtColor(cv2.resize(ref_bgr, (64, 92)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    return _ncc(a, b[::-1, ::-1]) - _ncc(a, b)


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
                 flip_revisit_votes=8):
        self.alpha, self.confirm, self.agree = alpha, confirm, np.radians(agree_deg)
        self.flip_revisit, self.flip_revisit_votes = flip_revisit, flip_revisit_votes
        self.q = None
        self.R = None
        self.t = None
        self.raw_R = None
        self.n_agree = 0
        self.flip_score = 0.0
        self.flip_votes = 0
        self.flip_decided = False

    def update(self, frame_gray, quad, K):
        q = refine_corners(frame_gray, _portrait_order(quad))
        rolls = [np.roll(q, k, axis=0) for k in range(4)]
        ready = self.n_agree >= self.confirm
        if ready:
            q = min(rolls, key=lambda c: np.linalg.norm(c - self.q))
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

        Decides on the first usable frame and can later overturn that on sustained strong
        evidence. The old check decided once and latched for the life of the track, so one
        ambiguous frame left a model backwards until the track broke; a true running vote was
        worse again, oscillating as soon as the margins were noisy (see EXPERIMENTS.md).
        """
        if self.R is None:
            return
        self.flip_score += float(margin)
        self.flip_votes += 1
        if not self.flip_decided:
            # Decide on the first usable frame, as the old one-shot check did: waiting leaves a
            # new card briefly backwards, and the margin is no more trustworthy averaged than
            # alone -- on real frames it is biased per card, not just noisy.
            if self.flip_score > 0:
                self.flip()
            self.flip_decided = True
            self.flip_score, self.flip_votes = 0.0, 0
            return
        # Only overturn that decision on sustained, strong evidence, so this can correct a clearly
        # wrong read without ever thrashing on a marginal one.
        if self.flip_votes >= self.flip_revisit_votes:
            if self.flip_score / self.flip_votes > self.flip_revisit:
                self.flip()
            self.flip_score, self.flip_votes = 0.0, 0

    def flip(self):
        """Turn the card's notion of top by 180 deg (corner order and pose)."""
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
