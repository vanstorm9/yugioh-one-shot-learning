#!/usr/bin/env python3
"""
Build an eval set from the WCS 2025 final overhead cam (YouTube ax8AUgBOhQw).

Input is the 1 fps pilot extraction: field frames (the 883x882 overhead-cam
crop) and spotlight->field links, whose labels come from the broadcast's
spotlight panel. Link boxes are only ~30% right, so this runs in two steps:

  python build_youtube_evalset.py sheets     # crops + contact sheets to verify
  python build_youtube_evalset.py build      # write the eval set from VERIFIED

`build` writes eval_youtube_wcs/{crops,manifest.json} in the same format as
eval_real, one entry per frame, N_FRAMES consecutive frames per link so the
set can also be scored with temporal pooling (`track` field).
"""

import os
import json
import argparse

import cv2
import numpy as np

PILOT    = "/tmp/ytpilot"
FIELD    = os.path.join(PILOT, "field")
LINKS    = os.path.join(PILOT, "links3.json")
DB       = "./cardDatabaseFull"
OUT      = "./eval_youtube_wcs"
N_FRAMES = 5
PAD      = 6
MIN_CORR = 0.6

# Links that passed visual verification (2026-10-28), as link -> (quarter turns
# counter-clockwise to make the card upright, label override or None). The
# cam sees the table side-on and players place cards at any rotation. #29's
# title reads K9-17 "Ripper", not the spotlighted Werewolf. #18 was dropped:
# its art matches #21 (Dr. Mad Love), not its Hollie Sue label.
VERIFIED = {
    0: (1, None), 8: (2, None), 9: (1, None), 11: (1, None), 13: (1, None),
    14: (1, None), 21: (1, None),
    29: (1, "K917-Ripper-0-27420823"),
    30: (3, None), 31: (3, None), 32: (3, None), 33: (3, None), 36: (3, None),
    38: (3, None), 44: (3, None),
}


def base_name(folder):
    return folder.rsplit("-", 2)[0]


def field_frame(t):
    # ffmpeg fps=1 numbers frames from 1 at t=0.
    return os.path.join(FIELD, f"{t + 1:05d}.jpg")


def crop(img, box, pad=PAD):
    x0, y0, x1, y1 = box
    h, w = img.shape[:2]
    return img[max(0, y0 - pad):min(h, y1 + pad), max(0, x0 - pad):min(w, x1 + pad)]


def ref_image(folder):
    d = os.path.join(DB, folder)
    return cv2.imread(os.path.join(d, sorted(os.listdir(d))[0]))


def fit(img, h):
    return cv2.resize(img, (max(1, int(img.shape[1] * h / img.shape[0])), h))


def sheets(links):
    os.makedirs(os.path.join(OUT, "sheets"), exist_ok=True)
    rows = []
    for i, l in enumerate(links):
        if l["why"] != "ok":
            continue
        img = cv2.imread(field_frame(l["post"]))
        if img is None:
            continue
        q = fit(crop(img, l["link"], pad=40), 220)
        r = fit(ref_image(l["card"]), 220)
        row = np.full((240, 620, 3), 255, np.uint8)
        row[10:230, 10:10 + min(q.shape[1], 380)] = q[:, :380]
        row[10:230, 400:400 + r.shape[1]] = r[:, :210]
        cv2.putText(row, f"#{i} {base_name(l['card'])[:28]}", (10, 236),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
        rows.append(row)
    for s in range(0, len(rows), 8):
        cv2.imwrite(os.path.join(OUT, "sheets", f"sheet_{s // 8}.jpg"),
                    np.vstack(rows[s:s + 8]))
    print(f"{len(rows)} links -> {OUT}/sheets")


def grey_small(c):
    return cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), (32, 32)).astype(np.float32).ravel()


def build(links):
    os.makedirs(os.path.join(OUT, "crops"), exist_ok=True)
    manifest = []
    for i, (rot, label) in VERIFIED.items():
        l = links[i]
        first = None
        for k in range(N_FRAMES):
            t = l["post"] + k
            img = cv2.imread(field_frame(t))
            if img is None:
                continue
            c = np.rot90(crop(img, l["link"]), rot).copy()
            # The verified frame is the first; later ones drop out if a hand
            # covers the card or it is picked up.
            g = grey_small(c)
            if first is None:
                first = g
            elif np.corrcoef(first, g)[0, 1] < MIN_CORR:
                continue
            name = f"wcs_{i:02d}_{t:05d}.png"
            cv2.imwrite(os.path.join(OUT, "crops", name), c)
            grey = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
            manifest.append({
                "file": name, "frame": t, "box": l["link"], "track": i,
                "blur": float(cv2.Laplacian(grey, cv2.CV_64F).var()),
                "label": base_name(label or l["card"]),
            })
    json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w"), indent=2)
    print(f"{len(manifest)} crops from {len(VERIFIED)} links -> {OUT}")


ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["sheets", "build"])
args = ap.parse_args()
links = json.load(open(LINKS))
sheets(links) if args.cmd == "sheets" else build(links)
