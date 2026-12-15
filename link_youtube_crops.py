#!/usr/bin/env python3
"""
Crop the physical card on the table for each spotlight event in build_youtube_dataset.py clips.

For each event: median the field over a few seconds before and after the spotlight (hands are
transient, a placed card persists), take every card-sized change that stays stable afterwards on
the owner's half as a candidate, drop removals and candidates a small card-vs-junk classifier
(hands, deck piles, webcams, bare mat) rejects, score the rest with the frozen base DINOv2 against
the labelled card and every other card spotlighted in the same window, assign one-to-one, then cut
several real frames of the winning box (blur, glare, partial occlusion included).

The classifier is a logistic regression on base-DINOv2 embeddings, trained from crops reviewed by
hand (`verified` in crops.jsonl) with --train-cardness. The base model can tell a card from a hand
even when it can't tell which card it is (label rank is often in the thousands for these crops).

The base model is used on purpose: crops are meant to evaluate the fine-tuned model, so the
fine-tuned model must not choose them. `label_rank_base` is recorded so selection bias toward
easy crops can be measured.

Output: <root>/crops/<id>/e<event>_<k>.jpg and <root>/crops/<id>/crops.jsonl

Usage:
  python link_youtube_crops.py --ids ax8AUgBOhQw SbgsbWSGvg0
  python link_youtube_crops.py --all
  python link_youtube_crops.py --train-cardness
"""

import argparse
import glob
import json
import os
import subprocess

import cv2
import joblib
import numpy as np
from scipy import ndimage

from yugioh_utils import DINOv2Extractor

ap = argparse.ArgumentParser()
ap.add_argument("--ids", nargs="*", default=[])
ap.add_argument("--all", action="store_true", help="every clips/<id> with a meta.json")
ap.add_argument("--root", default=os.path.expanduser("~/data/yt_tournament"))
ap.add_argument("--index-npy", default="savedModels/dino_index_base.faiss.npy")
ap.add_argument("--index-meta", default="savedModels/dino_meta_base.json")
ap.add_argument("--per-event", type=int, default=6, help="max real-frame crops kept per event")
ap.add_argument("--window", type=float, default=30.0, help="events within this many s compete for blobs")
ap.add_argument("--min-card", type=float, default=0.5, help="card-vs-junk probability needed to keep a crop")
ap.add_argument("--train-cardness", action="store_true", help="fit the card-vs-junk filter from verified crops")
ap.add_argument("--sheet", nargs="+", metavar=("ID", "OUT"), help="render a review sheet: ID OUT [start]")
ap.add_argument("--decide", nargs="+", metavar="ARG", help="ID event:j|n ... (accept candidate j / reject)")
args = ap.parse_args()

SW, SH = 640, 360          # diff resolution
DIFF_T = 28                # per-pixel mean-abs RGB change counted as "changed"
MIN_MARGIN = 0.03          # label must beat the best competing window card by this much
CARDNESS = os.path.join(args.root, "cache", "cardness_lr.joblib")


def decode(path, w=SW, h=SH):
    """All frames of a clip at 1 fps, downscaled, as uint8 (N, h, w, 3) RGB."""
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", path, "-vf", f"fps=1,scale={w}:{h}",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def full_frame(path, t):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", path, "-frames:v", "1",
                          "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True, check=True).stdout
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def blobs(pre, post, mask):
    d = np.abs(post.astype(np.int16) - pre.astype(np.int16)).mean(2)
    m = ndimage.binary_opening(ndimage.binary_closing((d > DIFF_T) & mask, iterations=2), iterations=2)
    lab, _ = ndimage.label(m)
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab)):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        fill = (lab[sl] == i + 1).mean()
        # Card at 640x360 is ~40x57 on overhead streams; allow close/table cams up to ~4x that.
        if 500 < h * w < 14000 and 0.5 < h / w < 2.0 and fill > 0.45:
            out.append((sl[1].start, sl[0].start, sl[1].stop, sl[0].stop))
    return out


def placed_card(p1, p2):
    """A placed card looks the same across the whole post window; hands and shuffles don't.

    Edge-density and rectangularity tests were tried and dropped: the marbled playmat is as
    edge-dense as a card face, and Xyz/overlay plays land on top of existing cards.
    """
    return np.abs(p1.astype(np.int16) - p2.astype(np.int16)).mean() < 8


def crop(img, box, sx, sy, pad=0.08):
    x0, y0, x1, y1 = box
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    return img[max(0, int((y0 - py) * sy)):int((y1 + py) * sy), max(0, int((x0 - px) * sx)):int((x1 + px) * sx)]


def orientations(c):
    """Upright candidates: opponents' cards are upside down, defence position is sideways."""
    if c.shape[1] > c.shape[0]:
        return [cv2.rotate(c, cv2.ROTATE_90_CLOCKWISE), cv2.rotate(c, cv2.ROTATE_90_COUNTERCLOCKWISE)]
    return [c, cv2.rotate(c, cv2.ROTATE_180)]


class Scorer:
    def __init__(self):
        self.ext = DINOv2Extractor(lora_checkpoint=None)
        self.V = np.load(args.index_npy)
        with open(args.index_meta) as fh:
            names = [m["card_name"] for m in json.load(fh)]
        self.card_ids = {}
        self.rows = []
        for i, n in enumerate(names):
            self.rows.append(self.card_ids.setdefault(n, len(self.card_ids)))
        self.rows = np.array(self.rows)
        self.clf = joblib.load(CARDNESS) if os.path.exists(CARDNESS) else None

    def p_card(self, c):
        if self.clf is None:
            return 1.0
        return float(self.clf.predict_proba(self.ext.extract_array(c)[None])[0, 1])

    def embed(self, c):
        return max((self.ext.extract_array(o) for o in orientations(c)),
                   key=lambda v: float((self.V @ v).max()))

    def per_card(self, v):
        s = self.V @ v
        best = np.full(len(self.card_ids), -1.0, np.float32)
        np.maximum.at(best, self.rows, s)
        return best



def owner_side(e, meta, sx):
    """With one spotlight panel per player, the panel's side of the screen is the owner's half."""
    if len(meta["panels"]) != 2:
        return None
    cx = (meta["panels"][e["panel"]]["box_src"][0] + meta["panels"][e["panel"]]["box_src"][2]) / 2
    return "left" if cx / sx < SW / 2 else "right"


CELL = 20


def find_pile_cells(meta, vdir, events, mask):
    """Grid cells that change on a large share of events: deck, graveyard, extra deck piles."""
    hits = {}
    for c in meta["clips"]:
        ev = [e for e in events if c["src_start"] <= e["start"] <= c["src_end"]]
        if not ev:
            continue
        frames = decode(os.path.join(vdir, c["file"]))
        for e in ev:
            a = int(e["start"] - c["src_start"])
            pre, post = frames[max(0, a - 12):max(1, a - 1)], frames[a + 3:a + 27]
            if len(pre) < 4 or len(post) < 4:
                continue
            for x0, y0, x1, y1 in blobs(np.median(pre, 0).astype(np.uint8), np.median(post, 0).astype(np.uint8), mask):
                cell = ((x0 + x1) // 2 // CELL, (y0 + y1) // 2 // CELL)
                hits[cell] = hits.get(cell, 0) + 1
    n = max(1, len(events))
    return {cell for cell, k in hits.items() if k / n > 0.25 and k >= 4}


def pile_zone(box, cells):
    cx, cy = (box[0] + box[2]) // 2 // CELL, (box[1] + box[3]) // 2 // CELL
    return any((cx + dx, cy + dy) in cells for dx in (-1, 0, 1) for dy in (-1, 0, 1))


def link_video(vid, sc):
    vdir = os.path.join(args.root, "clips", vid)
    with open(os.path.join(vdir, "meta.json")) as fh:
        meta = json.load(fh)
    W, H = meta["src_res"]
    sx, sy = W / SW, H / SH
    mask = np.ones((SH, SW), bool)
    for p in meta["panels"]:
        x0, y0, x1, y1 = p["box_src"]
        # max(0, ...): a panel flush to the frame edge gives a negative start, which
        # numpy reads from the far end, so the slice comes out empty and the panel is
        # left unmasked - its clean card render then wins as a "physical card".
        mask[max(0, int(y0 / sy) - 4):int(y1 / sy) + 4,
             max(0, int(x0 / sx) - 4):int(x1 / sx) + 4] = False
    odir = os.path.join(args.root, "crops", vid)
    os.makedirs(odir, exist_ok=True)
    rdir = odir
    review = []
    events = [e for e in meta["events"] if e["card"] in sc.card_ids]
    pile_cells = find_pile_cells(meta, vdir, events, mask)
    by_clip = {}
    for ei, e in enumerate(events):
        c = next((c for c in meta["clips"] if c["src_start"] <= e["start"] <= c["src_end"]), None)
        if c:
            by_clip.setdefault(c["file"], (c, []))[1].append(ei)
    for fname, (clip, eis) in by_clip.items():
        path = os.path.join(vdir, fname)
        frames = decode(path)
        t0 = clip["src_start"]
        # Webcams, timers and LP counters change in nearly every frame; a hand passes over a zone
        # only now and then. Mask the near-constantly changing pixels.
        moving = (np.abs(np.diff(frames.astype(np.int16), axis=0)).mean(3) > 20).mean(0)
        fmask = mask & (moving < 0.35)
        cands = []
        for ei in eis:
            side = owner_side(events[ei], meta, sx)
            e = events[ei]
            a = int(e["start"] - t0)
            pre = frames[max(0, a - 12):max(1, a - 1)]
            post = frames[a + 3:min(len(frames), a + 27)]
            if len(pre) < 4 or len(post) < 12:
                continue
            A, Bm = np.median(pre, 0).astype(np.uint8), np.median(post, 0).astype(np.uint8)
            h = len(post) // 2
            P1, P2 = np.median(post[:h], 0), np.median(post[h:], 0)
            for box in blobs(A, Bm, fmask):
                x0, y0, x1, y1 = box
                if not placed_card(P1[y0:y1, x0:x1], P2[y0:y1, x0:x1]):
                    continue
                cx = (x0 + x1) / 2
                if side is not None and (cx < SW / 2) != (side == "left"):
                    continue
                # Hands linger right after placement, so take the representative frame from the
                # late half of the window, closest to that half's median.
                k = int(np.argmin([np.abs(f[y0:y1, x0:x1].astype(np.int16) - P2[y0:y1, x0:x1]).mean() for f in post[h:]]))
                tl = a + 3 + h + k
                img = full_frame(path, tl)
                p_card = sc.p_card(crop(img, box, sx, sy))
                if p_card < args.min_card:
                    continue
                v_post = sc.embed(crop(img, box, sx, sy))
                pre_img = cv2.cvtColor(cv2.resize(A, (W, H)), cv2.COLOR_RGB2BGR)
                v_pre = sc.embed(crop(pre_img, box, sx, sy))
                cands.append({"ei": ei, "box": box, "t": tl, "v": v_post, "v_pre": v_pre, "ref": P2, "p_card": p_card})
        cands = [cd for cd in cands if not pile_zone(cd["box"], pile_cells)]
        # Score every candidate against every event card in its competition window.
        for cd in cands:
            cd["cards"] = sc.per_card(cd["v"])
        pairs = []
        for ci, cd in enumerate(cands):
            e = events[cd["ei"]]
            rivals = [events[j]["card"] for j in eis
                      if j != cd["ei"] and abs(events[j]["start"] - e["start"]) <= args.window]
            lab = sc.card_ids[e["card"]]
            s_lab = float(cd["cards"][lab])
            # A card leaving the zone diffs just like one arriving; keep only arrivals.
            if float(sc.per_card(cd["v_pre"])[lab]) >= s_lab:
                continue
            s_riv = max((float(cd["cards"][sc.card_ids[r]]) for r in rivals if r in sc.card_ids), default=-1.0)
            cd.update(s_lab=s_lab, s_riv=s_riv, margin=s_lab - max(s_riv, 0.0))
            pairs.append((cd["margin"], ci, cd["ei"]))
        taken, assigned = set(), {}
        for margin, ci, ei in sorted(pairs, reverse=True):
            if ci in taken or ei in assigned or margin < MIN_MARGIN:
                continue
            taken.add(ci)
            assigned[ei] = ci
        # Up to 3 candidates per event for review: the automatic pick first, then by margin.
        for ei in eis:
            mine = sorted((ci for _, ci, e2 in pairs if e2 == ei), key=lambda ci: -cands[ci]["margin"])
            if ei in assigned:
                mine = [assigned[ei]] + [ci for ci in mine if ci != assigned[ei]]
            ev_idx = meta["events"].index(events[ei])
            for j, ci in enumerate(mine[:3]):
                cd = cands[ci]
                x0, y0, x1, y1 = cd["box"]
                fn = f"e{ev_idx:03d}_c{j}.jpg"
                cv2.imwrite(os.path.join(rdir, fn), crop(full_frame(path, cd["t"]), cd["box"], sx, sy),
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                review.append({"id": vid, "event": ev_idx, "card": events[ei]["card"], "cand": j, "file": fn,
                               "clip": fname, "box": [int(v) for v in cd["box"]], "t_local": int(cd["t"]),
                               "a_local": int(events[ei]["start"] - t0), "auto": ei in assigned and j == 0,
                               "sim_label_base": round(cd["s_lab"], 3), "sim_best_rival": round(cd["s_riv"], 3),
                               "label_rank_base": int((cd["cards"] > cd["cards"][sc.card_ids[events[ei]["card"]]]).sum()) + 1,
                               "p_card": round(cd["p_card"], 3), "decision": None})
    with open(os.path.join(odir, "review.jsonl"), "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in review)
    print(json.dumps({"id": vid, "events": len(events), "with_candidates": len({r["event"] for r in review}),
                      "auto_picked": sum(r["auto"] for r in review), "candidates": len(review)}), flush=True)


def extract_frames(vid, cand, sc):
    """Real-frame crops of an accepted candidate's box across the time it stays on the table."""
    vdir = os.path.join(args.root, "clips", vid)
    with open(os.path.join(vdir, "meta.json")) as fh:
        meta = json.load(fh)
    W, H = meta["src_res"]
    sx, sy = W / SW, H / SH
    clip = next(c for c in meta["clips"] if c["file"] == cand["clip"])
    path = os.path.join(vdir, cand["clip"])
    frames = decode(path)
    a = cand["a_local"]
    post = frames[a + 3:min(len(frames), a + 27)]
    x0, y0, x1, y1 = cand["box"]
    ref = np.median(post[len(post) // 2:], 0)[y0:y1, x0:x1].astype(np.int16)
    occl = [np.abs(f[y0:y1, x0:x1].astype(np.int16) - ref).mean() for f in frames]
    span = [t for t in range(a + 1, min(len(frames), a + 60)) if occl[t] < 40]
    pick = sorted({cand["t_local"], *[span[i] for i in np.linspace(0, len(span) - 1, min(len(span), args.per_event)).astype(int)]})
    rows = []
    for k, tl in enumerate(pick[:args.per_event]):
        c_img = crop(full_frame(path, tl), cand["box"], sx, sy)
        if sc.p_card(c_img) < args.min_card and tl != cand["t_local"]:
            continue
        fn = f"e{cand['event']:03d}_{k}.jpg"
        cv2.imwrite(os.path.join(args.root, "crops", vid, fn), c_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append({"id": vid, "event": cand["event"], "card": cand["card"], "file": fn,
                     "src_t": round(clip["src_start"] + tl, 2),
                     "box_src": [round(x0 * sx), round(y0 * sy), round(x1 * sx), round(y1 * sy)],
                     "occlusion": round(float(occl[tl]), 1), "label_rank_base": cand["label_rank_base"],
                     "verified": True})
    return rows


def decide(vid, decisions, sc):
    """decisions per event: 'ev:j' accept candidate j; 'ev:n' none is the labelled card (real cards,
    so they are not junk examples); 'ev:x' all candidates are junk (hands, piles, webcams, bare mat)."""
    odir = os.path.join(args.root, "crops", vid)
    with open(os.path.join(odir, "review.jsonl")) as fh:
        review = [json.loads(line) for line in fh]
    crops_path = os.path.join(odir, "crops.jsonl")
    crops = []
    if os.path.exists(crops_path):
        with open(crops_path) as fh:
            crops = [json.loads(line) for line in fh]
    for d in decisions:
        ev, choice = d.split(":")
        ev = int(ev)
        crops = [r for r in crops if r["event"] != ev]
        for r in review:
            if r["event"] != ev:
                continue
            if choice in ("n", "x"):
                r["decision"] = {"n": "reject_wrong", "x": "reject_junk"}[choice]
            else:
                r["decision"] = "accept" if r["cand"] == int(choice) else "reject_wrong"
            if r["decision"] == "accept":
                crops += extract_frames(vid, r, sc)
    with open(os.path.join(odir, "review.jsonl"), "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in review)
    with open(crops_path, "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in crops)
    print(vid, sum(r["decision"] == "accept" for r in review), "accepted events,",
          len({r["event"] for r in review if r["decision"] is None}), "undecided,", len(crops), "verified crops")


def sheet(vid, out, start=0, n=24):
    """Review sheet: per event the reference render, then candidates c0 (automatic pick) .. c2."""
    from PIL import Image, ImageDraw
    odir = os.path.join(args.root, "crops", vid)
    with open(os.path.join(odir, "review.jsonl")) as fh:
        review = [json.loads(line) for line in fh]
    evs = sorted({r["event"] for r in review})[start:start + n]
    W, H, cols = 110, 160, 3
    img = Image.new("RGB", (cols * (4 * W + 10), ((len(evs) + cols - 1) // cols) * (H + 14)), "white")
    d = ImageDraw.Draw(img)
    for k, ev in enumerate(evs):
        rs = sorted((r for r in review if r["event"] == ev), key=lambda r: r["cand"])
        x, y = (k % cols) * (4 * W + 10), (k // cols) * (H + 14)
        ref = Image.open(min(glob.glob(f"cardDatabaseFull/{rs[0]['card']}/*"))).convert("RGB")
        img.paste(ref.resize((W, H)), (x, y + 14))
        for r in rs:
            c = Image.open(os.path.join(odir, r["file"])).convert("RGB")
            if c.width > c.height:
                c = c.rotate(90, expand=True)
            img.paste(c.resize((W, H)), (x + W * (r["cand"] + 1), y + 14))
        d.text((x + 2, y + 1), f"e{ev} {rs[0]['card'][:34]}", fill="black")
    img.save(out, quality=85)
    print(out, f"events {evs[0] if evs else '-'}..{evs[-1] if evs else '-'}")


def train_cardness():
    from sklearn.linear_model import LogisticRegression
    ext = DINOv2Extractor(lora_checkpoint=None)
    X, y, groups = [], [], []
    for d in glob.glob(os.path.join(args.root, "crops", "*")):
        labelled = []
        for name, key in (("crops.jsonl", "verified"), ("review.jsonl", "decision")):
            p = os.path.join(d, name)
            if os.path.exists(p):
                with open(p) as fh:
                    for r in map(json.loads, fh):
                        # Wrong-card rejections are real cards, so they are not junk examples.
                        if r.get(key) == "reject_wrong" or r.get("reject_kind") == "wrong":
                            continue
                        v = {"accept": True, "reject_junk": False}.get(r.get(key), r.get(key))
                        if v is not None:
                            labelled.append((r["file"], int(v), r["id"]))
        for fn, v, vid in labelled:
            X.append(ext.extract_array(cv2.imread(os.path.join(d, fn))))
            y.append(v)
            groups.append(vid)
    X, y, groups = np.array(X), np.array(y), np.array(groups)
    vids = sorted(set(groups))
    print(f"{len(y)} verified crops from {len(vids)} videos, {y.mean():.2f} positive")
    for v in vids:  # leave-one-video-out: the honest number for a new stream
        tr = groups != v
        if len(set(y[tr])) < 2 or len(set(y[~tr])) < 2:
            continue
        pr = LogisticRegression(max_iter=2000).fit(X[tr], y[tr]).predict_proba(X[~tr])[:, 1] >= args.min_card
        tp = int((pr & (y[~tr] == 1)).sum())
        print(f"  held-out {v}: precision {tp / max(1, pr.sum()):.2f} recall {tp / max(1, (y[~tr] == 1).sum()):.2f}")
    os.makedirs(os.path.dirname(CARDNESS), exist_ok=True)
    joblib.dump(LogisticRegression(max_iter=2000).fit(X, y), CARDNESS)
    print("saved", CARDNESS)


def main():
    if args.train_cardness:
        train_cardness()
        return
    if args.sheet:
        sheet(args.sheet[0], args.sheet[1], int(args.sheet[2]) if len(args.sheet) > 2 else 0)
        return
    if args.decide:
        decide(args.decide[0], args.decide[1:], Scorer())
        return
    ids = list(args.ids)
    if args.all:
        ids += [os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(args.root, "clips", "*", "meta.json"))]
    sc = Scorer()
    for vid in dict.fromkeys(ids):
        link_video(vid, sc)


if __name__ == "__main__":
    main()
