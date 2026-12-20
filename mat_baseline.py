"""Empty-playmat baseline: tells the mat's printed card zones apart from real cards on them.

A frame of the empty mat is kept with the zones the detector finds in it. Later frames are
registered to it by a homography (the mat is a textured plane, so this survives a handheld
camera), and a detection whose spot on the mat still looks like the empty baseline is mat art.
"""
import cv2
import numpy as np

WORK_W = 640          # registration and patch comparison run at this frame width
WARP = (48, 68)       # zones are warped at this size, then compared as PATCH colour thumbnails
PATCH = (12, 17)
MIN_VISIBLE = 0.4     # a zone mostly outside the frame is not compared (it stays a card)


def _small(frame):
    s = WORK_W / frame.shape[1]
    return cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), s


def _patch(img, quad):
    """Colour thumbnail of the quad and a mask of its pixels that fell inside the image."""
    dst = np.float32([[0, 0], [WARP[0], 0], [WARP[0], WARP[1]], [0, WARP[1]]])
    M = cv2.getPerspectiveTransform(np.float32(quad), dst)
    p = cv2.resize(cv2.warpPerspective(img, M, WARP), PATCH, interpolation=cv2.INTER_AREA)
    inside = cv2.warpPerspective(np.ones(img.shape[:2], np.uint8), M, WARP)
    return p.astype(np.float32), cv2.resize(inside, PATCH, interpolation=cv2.INTER_AREA) == 1


def _ncc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))


def _order(quad):
    """Corners as top-left, top-right, bottom-right, bottom-left so patches never mirror."""
    q = np.float32(quad).reshape(4, 2)
    s, d = q.sum(1), np.diff(q, axis=1).ravel()
    return np.float32([q[s.argmin()], q[d.argmin()], q[s.argmax()], q[d.argmax()]])


def _sharpness(gray):
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def _inside(poly, pt):
    return cv2.pointPolygonTest(poly, (float(pt[0]), float(pt[1])), False) >= 0


class MatBaseline:
    """Feed every frame to update(). Once >= min_zones card backs hold for steady_frames, the
    sharpest of those frames starts the map; for learn_frames after that, zones seen in sharp
    registered frames are added, so panning over the empty mat during that window covers it.
    """

    def __init__(self, min_zones=6, steady_frames=15, learn_frames=150, same_ncc=0.8,
                 min_inliers=30):
        self.min_zones, self.steady_frames, self.learn_frames = min_zones, steady_frames, learn_frames
        self.same_ncc, self.min_inliers = same_ncc, min_inliers
        self.orb = cv2.ORB_create(800)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.reset()

    def reset(self):
        self.ready = False
        self._run = []          # (sharpness, frame, quads) of the current streak of mat-like frames

    @property
    def learning(self):
        return self.ready and self._learn_left > 0

    def register(self, frame):
        """(small frame, scale, homography to the mat or None). Needs no detections, so it can
        run alongside the detector; pass the result to update()."""
        small, s = _small(frame)
        return small, s, self._homography(small) if self.ready else None

    def update(self, frame, quads, is_back, reg=None):
        """quads: (N, 4, 2) full-res corners; is_back: one bool per quad, True for the detector's
        card_back class. Returns one bool per quad, True for unchanged mat art.

        Only card_back quads are learned as zones: a face-up card present while the mat is learned
        would otherwise be stored as mat art and subtracted before it could be recognised.
        """
        out = np.zeros(len(quads), dtype=bool)
        back_quads = np.asarray(quads)[np.asarray(is_back, dtype=bool)]
        if not self.ready:
            self._observe(frame, back_quads)
            return out
        small, s, H = reg or self.register(frame)
        if H is None:
            return out
        H_inv = np.linalg.inv(H)
        for i, q in enumerate(quads):
            c = cv2.perspectiveTransform(np.float32(q).reshape(1, 4, 2) * s, H)[0].mean(0)
            for z, (ref, ref_in) in zip(self.zones, self.patches):
                if not _inside(z, c):
                    continue
                cur, cur_in = _patch(small, cv2.perspectiveTransform(z.reshape(1, 4, 2), H_inv)[0])
                both = cur_in & ref_in
                out[i] = both.mean() >= MIN_VISIBLE and _ncc(cur[both], ref[both]) >= self.same_ncc
                break
        if self.learning:
            self._learn_left -= 1
            self._grow(small, s, back_quads, H)
        return out

    def _observe(self, frame, back_quads):
        if len(back_quads) < self.min_zones:
            self._run = []
            return
        self._run.append((_sharpness(cv2.cvtColor(_small(frame)[0], cv2.COLOR_BGR2GRAY)), frame, back_quads))
        if len(self._run) < self.steady_frames:
            return
        self._sharp, frame, quads = max(self._run, key=lambda r: r[0])
        small, s = _small(frame)
        kp, des = self.orb.detectAndCompute(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), None)
        self.pts, self.des = np.float32([k.pt for k in kp]).reshape(-1, 2), des
        self.zones = [_order(q) * s for q in quads]
        self.patches = [_patch(small, z) for z in self.zones]
        self.ready, self._run, self._learn_left = True, [], self.learn_frames

    def _homography(self, small):
        """Homography from this frame (WORK_W pixels) to mat coordinates, or None."""
        kp, des = self.orb.detectAndCompute(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), None)
        if des is None or len(kp) < self.min_inliers:
            return None
        pairs = [m for m, n in (p for p in self.matcher.knnMatch(des, self.des, k=2) if len(p) == 2)
                 if m.distance < 0.75 * n.distance]
        if len(pairs) < self.min_inliers:
            return None
        src = np.float32([kp[m.queryIdx].pt for m in pairs])
        H, inl = cv2.findHomography(src, self.pts[[m.trainIdx for m in pairs]], cv2.RANSAC, 4.0)
        if H is None or inl.sum() < self.min_inliers:
            return None
        return H

    def _grow(self, small, s, back_quads, H):
        # A zone learned from a motion-blurred view never matches a sharp one later.
        if _sharpness(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)) < 0.5 * self._sharp:
            return
        h, w = small.shape[:2]
        for q in back_quads:
            q = np.float32(q).reshape(4, 2) * s
            if (q < 0).any() or (q[:, 0] >= w).any() or (q[:, 1] >= h).any():
                continue        # only whole zones: a cut-off one would be learned cut off
            z = _order(cv2.perspectiveTransform(q.reshape(1, 4, 2), H)[0])
            c = z.mean(0)
            if any(_inside(o, c) or _inside(z, o.mean(0)) for o in self.zones):
                continue
            self.zones.append(z)
            self.patches.append(_patch(small, cv2.perspectiveTransform(z.reshape(1, 4, 2),
                                                                       np.linalg.inv(H))[0]))
