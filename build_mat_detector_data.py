#!/usr/bin/env python3
"""
Detector training data for the playmat's printed card zones.

Source frames are stretches of webcam recordings where the mat is still empty, so every
detection in them is printed mat art. Each frame is written:
  - as is, labelled with every printed zone as --zone-class (or an empty label file, which
    teaches the zones as background, when --zone-class is -1), and
  - as --composites copies with real cards pasted onto random printed zones: card backs
    (class 1), opaque-sleeve backs (--sleeve-class) and fronts (class 0) with a drop shadow,
    blurred to match the frame. These are the hard positives: a real back lying on a zone
    that looks like a back. Zones left bare in a composite are labelled as zones too, so a
    given zone is never a labelled object in one image and background in the next.

Writes detection_stream/mat_train/{images,labels}; train_rounds.py picks it up.

  python build_mat_detector_data.py                                   # zones as background
  python build_mat_detector_data.py --zone-class 3 --sleeve-class 2   # round 9 taxonomy
"""
import argparse
import glob
import os
import random

import cv2
import numpy as np
from ultralytics import YOLO

from generate_detection_dataset import _sleeve
from mat_baseline import _small

# (video, first frame, last frame): the mat is empty. eval_mat/labels.json frames are later in
# A, and B's labelled frame 195 is excluded with a margin.
EMPTY = [("recordings/live_20261208_000505_clean.mp4", 0, 330),
         ("recordings/live_20261208_154619_clean.mp4", 120, 165),
         ("recordings/live_20261208_154619_clean.mp4", 225, 265)]

ap = argparse.ArgumentParser()
ap.add_argument("--detector", default="savedModels/detector_obb_round4.pt")
ap.add_argument("--out", default="detection_stream/mat_train")
ap.add_argument("--every", type=int, default=3)
ap.add_argument("--composites", type=int, default=5)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--opaque-p", type=float, default=0.0,
                help="Fraction of pasted backs that are opaque sleeves (solid, art or texture)")
ap.add_argument("--zone-class", type=int, default=-1,
                help="Class id for the mat's printed card zones. -1 keeps them background "
                     "(the pre-round-9 behaviour); 3 labels them so the detector can name them.")
ap.add_argument("--sleeve-class", type=int, default=-1,
                help="Class id for opaque-sleeve backs. -1 lumps them in with card_back.")
a = ap.parse_args()
random.seed(a.seed)
np.random.seed(a.seed)

det = YOLO(a.detector)
# Standard backs only: the other files in card_backs/ are collages, hand photos and variants.
backs = [f"card_backs/{n}" for n in ("back_01.jpg", "back_02.jpg", "back_03.jpg", "card_back_0000.jpg",
                                     "card_back_0008.png", "card_back_0028.jpg")]
fronts = sorted(glob.glob("cardDatabaseFull/*/*.jpg"))
sleeve_art = fronts[::2]    # odd-indexed cards stay unseen for evaluating opaque sleeves
for d in ("images", "labels"):
    os.makedirs(os.path.join(a.out, d), exist_ok=True)

# Pasted-card appearance, tuned against real crops from the mat recordings (realism AUC).
LOOK = {"haze_front": (0.45, 0.7), "haze_back": (0.25, 0.5), "haze_grey": (180, 230),
        "tint_front": ((5, 20), (0, 5), (-5, 0)), "tint_back": ((-5, 5), (-8, 0), (10, 25)),
        "rim": (0.05, 0.12), "rim_grey": (120, 190), "rim_alpha": (0.4, 0.8), "glossy_p": 0.1,
        "gamma": (0.5, 0.85), "exposure_front": (0.9, 1.15), "exposure_back": (1.0, 1.25),
        "saturation_front": (1.1, 1.4), "saturation_back": (1.0, 1.15), "shutter": (0.2, 0.6), "defocus": (0.6, 1.2),
        "noise": (2.0, 4.0), "jpeg": (70, 92)}


def u(key):
    return random.uniform(*LOOK[key])


def sleeve(card, is_back):
    """Clear or matte sleeve: haze over the card and a translucent rim. Returns BGR and alpha."""
    if random.random() < LOOK["glossy_p"]:
        card = _sleeve(card)
        return card, np.ones(card.shape[:2], np.float32)
    a = u("haze_back" if is_back else "haze_front")
    # BGR tint of the haze: real fronts read slightly blue, real backs magenta.
    haze = np.float32([u("haze_grey")] * 3) + np.float32([random.uniform(*r) for r in
                                                          LOOK["tint_back" if is_back else "tint_front"]])
    card = card.astype(np.float32) * (1 - a) + haze * a
    # A sleeve washes out brightness but keeps more colour than a grey haze would.
    hsv = cv2.cvtColor(np.clip(card, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * u("saturation_back" if is_back else "saturation_front"), 0, 255)
    card = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    b = int(card.shape[1] * u("rim"))
    card = cv2.copyMakeBorder(card, b, b, b, b, cv2.BORDER_CONSTANT, value=[u("rim_grey")] * 3)
    alpha = np.full(card.shape[:2], u("rim_alpha"), np.float32)
    alpha[b:-b, b:-b] = 1.0
    return card, alpha


def opaque_sleeve():
    """The back of an opaque sleeve: a solid/gradient colour, character art, or a texture."""
    kind = random.random()
    if kind < 0.35:
        c0, c1 = np.random.randint(0, 256, 3), np.random.randint(0, 256, 3)
        t = np.linspace(0, random.uniform(0, 0.6), 350)[:, None, None]
        art = np.broadcast_to(c0 * (1 - t) + c1 * t, (350, 240, 3)) + np.random.normal(0, 4, (350, 240, 3))
        art = np.clip(art, 0, 255).astype(np.uint8)
    else:
        scan = cv2.imread(random.choice(sleeve_art))
        h, w = scan.shape[:2]
        if kind < 0.75:     # art box stretched to the whole sleeve
            art = scan[int(.18 * h):int(.66 * h), int(.12 * w):int(.88 * w)]
        else:               # a small crop blown up: an abstract pattern
            y, x = random.randint(0, h // 2), random.randint(0, w // 2)
            art = scan[y:y + h // 4, x:x + w // 4]
    return _sleeve(cv2.resize(art, (240, 350)))


def motion_kernel(v):
    """Line kernel along the camera's per-frame motion v (pixels)."""
    n = int(np.ceil(np.hypot(*v)))
    if n < 2:
        return None
    k = np.zeros((2 * n + 1, 2 * n + 1), np.float32)
    for t in np.linspace(-0.5, 0.5, 2 * n + 1):
        k[int(round(n + t * v[1])), int(round(n + t * v[0]))] = 1
    return k / k.sum()


def paste(img, card, alpha, quad, motion, gain, is_back):
    """Composite card onto quad as the camera saw the frame: shadow, white balance, the frame's
    own motion blur, defocus and noise. Returns the pasted quad."""
    h, w = card.shape[:2]
    # A real card sits roughly on its zone: slightly larger, turned and offset a little.
    c = quad.mean(0)
    t = np.radians(random.uniform(-8, 8))
    R = np.float32([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    q = (quad - c) @ R.T * random.uniform(1.0, 1.1) + c
    q = q + np.random.uniform(-0.06, 0.06, 2) * np.linalg.norm(quad[0] - quad[1])
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32(q))
    size = img.shape[1::-1]
    # A bright card on the black mat is over-exposed by the webcam: lifted, not just greyed.
    card = 255 * (card.astype(np.float32) / 255) ** u("gamma") * gain * u("exposure_back" if is_back else "exposure_front")
    warped = cv2.warpPerspective(card, M, size).astype(np.float32)
    mask = cv2.warpPerspective(alpha, M, size)
    off = np.float32([[1, 0, random.uniform(2, 8)], [0, 1, random.uniform(2, 8)]])
    shadow = cv2.GaussianBlur(cv2.warpAffine((mask > 0).astype(np.float32), off, size), (0, 0), 4) \
        * random.uniform(0.3, 0.6)
    k = motion_kernel(motion * u("shutter"))
    sg = u("defocus")
    for arr in (warped, mask):
        if k is not None:
            arr[:] = cv2.filter2D(arr, -1, k)
        arr[:] = cv2.GaussianBlur(arr, (0, 0), sg)
    warped += np.random.normal(0, u("noise"), warped.shape).astype(np.float32)
    out = img.astype(np.float32) * (1 - shadow[..., None])
    out = out * (1 - mask[..., None]) + warped * mask[..., None]
    img[:] = np.clip(out, 0, 255).astype(np.uint8)
    return np.float32(q)


def label_line(cls, q, w, h):
    return f"{cls} " + " ".join(f"{x / w:.6f} {y / h:.6f}" for x, y in q)


def clip_quad(q, w, h, min_keep=0.0):
    """Clamp a quad to the frame. Ultralytics drops the whole image/label pair when any
    coordinate falls outside 0..1, so an overhanging box costs every other label in that
    frame. Returns None when clamping would keep less than min_keep of the area."""
    q = np.float32(q)
    before = abs(cv2.contourArea(q))
    out = np.clip(q, [0, 0], [w - 1, h - 1]).astype(np.float32)
    if min_keep and (before <= 0 or abs(cv2.contourArea(out)) / before < min_keep):
        return None
    return out


n_img = n_card = n_zone = 0
for video, f0, f1 in EMPTY:
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    tag = os.path.basename(video)[:-4]
    prev = None
    for f in range(f0, f1 + 1):
        ok, frame = cap.read()
        if not ok:
            break
        if (f - f0) % a.every:
            prev = np.float32(cv2.cvtColor(_small(frame)[0], cv2.COLOR_BGR2GRAY))
            continue
        H, W = frame.shape[:2]
        r = det(frame, conf=0.5, verbose=False)[0]
        quads = r.obb.xyxyxyxy.cpu().numpy()
        inside = [(q[:, 0] >= 0).all() and (q[:, 1] >= 0).all() and (q[:, 0] < W).all() and (q[:, 1] < H).all()
                  for q in quads]
        # Pasting needs real zones: whole ones, not the odd huge false box over the floor.
        d1, d2 = quads[:, 2] - quads[:, 0], quads[:, 3] - quads[:, 1]
        area = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
        sane = (area < 3 * np.median(area)) if len(quads) else np.zeros(0, bool)
        zones = quads[np.array(inside, bool) & sane] if len(quads) else quads
        # Labelling is a wider net than pasting: a zone clipped by the frame edge is still a
        # zone, and leaving it unlabelled would teach the edge of the mat as background while
        # the identical zone one column in is taught as an object.
        zone_quads = quads[sane] if len(quads) else quads
        # The camera's motion into this frame blurs everything in it, pasted cards included;
        # the bright end of the frame gives its white balance.
        g = np.float32(cv2.cvtColor(_small(frame)[0], cv2.COLOR_BGR2GRAY))
        motion = np.float32(cv2.phaseCorrelate(prev, g)[0]) * (W / g.shape[1]) if prev is not None else np.zeros(2)
        bright = frame.reshape(-1, 3)[frame.reshape(-1, 3).sum(1) > np.percentile(frame.reshape(-1, 3).sum(1), 95)]
        gain = 1 + 0.5 * (bright.mean(0) / bright.mean() - 1)   # the brightest pixels are warm mat art
        name = f"mat_{tag}_{f:05d}"
        cv2.imwrite(os.path.join(a.out, "images", name + ".jpg"), frame)
        with open(os.path.join(a.out, "labels", name + ".txt"), "w") as fh:
            if a.zone_class >= 0 and len(zone_quads):
                clipped = [c for c in (clip_quad(q, W, H, 0.5) for q in zone_quads) if c is not None]
                if clipped:
                    fh.write("\n".join(label_line(a.zone_class, q, W, H) for q in clipped) + "\n")
                n_zone += len(clipped)
        n_img += 1
        for k in range(a.composites if len(zones) else 0):
            img, lines = frame.copy(), []
            chosen = random.sample(range(len(zones)), min(len(zones), random.randint(1, 8)))
            for i in chosen:
                is_back = random.random() < 0.6
                opaque = is_back and random.random() < a.opaque_p
                if opaque:
                    card = opaque_sleeve()
                    alpha = np.ones(card.shape[:2], np.float32)
                else:
                    card, alpha = sleeve(cv2.resize(cv2.imread(random.choice(backs if is_back else fronts)),
                                                    (240, 350)), is_back)
                q = paste(img, card, alpha, zones[i], motion, gain, is_back)
                cls = a.sleeve_class if (opaque and a.sleeve_class >= 0) else int(is_back)
                # Always clamp rather than skip: the card is already in the pixels, so
                # dropping its label would teach a real card as background.
                lines.append(label_line(cls, clip_quad(q, W, H), W, H))
            # A zone left bare is still printed mat art. Without this the same zone would be a
            # labelled object in one composite and unlabelled background in the next, which
            # teaches the detector to both find and suppress it. A zone now under a pasted card
            # is matched by centre, since zone_quads is a wider set than the paste targets.
            if a.zone_class >= 0:
                covered = [zones[i].mean(0) for i in chosen]
                for q in zone_quads:
                    side = np.linalg.norm(q[0] - q[1]) + 1e-6
                    if any(np.linalg.norm(q.mean(0) - c) < 0.5 * side for c in covered):
                        continue
                    c = clip_quad(q, W, H, 0.5)
                    if c is None:
                        continue
                    lines.append(label_line(a.zone_class, c, W, H))
                    n_zone += 1
            img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(u("jpeg"))])[1], 1)
            cv2.imwrite(os.path.join(a.out, "images", f"{name}_c{k}.jpg"), img)
            with open(os.path.join(a.out, "labels", f"{name}_c{k}.txt"), "w") as fh:
                fh.write("\n".join(lines) + "\n")
            n_img += 1
            n_card += len(lines)
print(f"wrote {n_img} images ({n_card} pasted cards, {n_zone} labelled mat zones) to {a.out}")
