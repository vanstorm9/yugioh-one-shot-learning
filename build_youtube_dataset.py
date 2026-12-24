#!/usr/bin/env python3
"""
Turn YouTube duel streams into trimmed, labelled clips.

Per video: download -> locate the broadcast "spotlight" panel(s) that show a clean
render of each card as it is played -> scan keyframes for spotlight events (labelled
against the full card DB) -> cut a window around each event -> re-encode -> delete
the original. Videos with no spotlight panel are recorded as such and skipped.

Output (outside the repo), per video under <root>/clips/<id>/:
  clip_<n>.mp4   1080p30 HEVC windows around spotlight events
  meta.json      panels, events (time, card, sim), clip source ranges
and one line per processed video in <root>/processed.jsonl (used to resume).

Usage:
  python build_youtube_dataset.py --ids ax8AUgBOhQw
  python build_youtube_dataset.py --local ~/data/yt_tournament/raw/ax8AUgBOhQw.mp4 --ids ax8AUgBOhQw --keep-source
  python build_youtube_dataset.py --ids-file ~/data/yt_tournament/discovery/batch1_ids.txt
  python build_youtube_dataset.py --queue ~/data/yt_tournament/discovery/queue.jsonl --priority 1 --limit 10
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

import av
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--ids", nargs="*", default=[])
ap.add_argument("--ids-file", help="one video id per line (ids can start with '-', which --ids can't take)")
ap.add_argument("--queue", help="discovery queue.jsonl to pull ids from")
ap.add_argument("--priority", type=int, default=1)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--local", help="use this file instead of downloading (single id)")
ap.add_argument("--keep-source", action="store_true", help="don't delete the downloaded original")
ap.add_argument("--retry-status", nargs="*", default=[],
                help="reprocess ids whose last status starts with one of these, e.g. no_spotlight_panel")
ap.add_argument("--root", default=os.path.expanduser("~/data/yt_tournament"))
ap.add_argument("--db", default="cardDatabaseFull")
ap.add_argument("--ytdlp", default="/tmp/ytpilot/venv/bin/yt-dlp")
ap.add_argument("--min-free-gb", type=float, default=40.0)
ap.add_argument("--pre", type=float, default=15.0, help="seconds kept before a spotlight event")
ap.add_argument("--post", type=float, default=25.0, help="seconds kept after a spotlight event ends")
ap.add_argument("--crf", type=int, default=24)
args = ap.parse_args()

CARD_AR = 0.686           # width / height of a Yu-Gi-Oh card
VEC_W, VEC_H = 24, 36
SPOT_SIM = 0.64           # segment-mean label threshold; scenes stay <0.63, darker highlight renders ~0.65-0.8
PANEL_SIM = 0.75          # stricter threshold while locating panels, so field cards can't pose as panels
DISC_W = 640              # discovery works on frames downscaled to this width
BACK = "__BACK__"
PANEL_PX = (96, 140)      # panel crops are piped out of ffmpeg at this size


def vec(arr):
    """24x36 mean-centred, L2-normalised RGB vector; must match the DB cache recipe."""
    a = np.asarray(Image.fromarray(arr).resize((VEC_W, VEC_H)), dtype=np.float32).ravel()
    a -= a.mean()
    return a / (np.linalg.norm(a) + 1e-6)


def load_db():
    """DB vectors with card-back placeholders removed and real backs added as BACK rows.

    Some DB entries' images are a generic card back (see drop_placeholder_cards.py); a
    spotlight panel idling on a card back would otherwise be labelled as those cards.
    """
    V, names = load_raw_db()
    backs = [vec(np.asarray(Image.open(f).convert("RGB"))) for f in sorted(glob.glob("card_backs/*"))]
    B = np.stack(backs).astype(np.float32)
    keep = (V @ B.T).max(1) < 0.92
    return (np.concatenate([V[keep], B]),
            [n for n, k in zip(names, keep) if k] + [BACK] * len(B))


def load_raw_db():
    cache = os.path.join(args.root, "cache")
    vp, np_ = os.path.join(cache, "db_vec24x36.npy"), os.path.join(cache, "db_names.json")
    if os.path.exists(vp) and os.path.exists(np_):
        with open(np_) as fh:
            return np.load(vp), json.load(fh)
    os.makedirs(cache, exist_ok=True)
    names, vecs = [], []
    for n in sorted(os.listdir(args.db)):
        fs = sorted(glob.glob(f"{args.db}/{n}/*.jpg") + glob.glob(f"{args.db}/{n}/*.png"))
        if fs:
            names.append(n)
            vecs.append(vec(np.asarray(Image.open(fs[0]).convert("RGB"))))
    V = np.stack(vecs).astype(np.float32)
    np.save(vp, V)
    with open(np_, "w") as fh:
        json.dump(names, fh)
    return V, names


def download(vid, tmp):
    out = os.path.join(tmp, f"{vid}.mp4")
    subprocess.run([args.ytdlp, "--cookies-from-browser", "chrome", "--no-update", "-q",
                    "-f", "bv*[height<=1080][vcodec^=avc1]/bv*[height<=1080]",
                    "--remux-video", "mp4", "-o", out, f"https://www.youtube.com/watch?v={vid}"],
                   check=True, timeout=3 * 3600)
    return out


def sample_frames(path, n=40):
    """n frames spread over the middle 90% of the video, at DISC_W width."""
    with av.open(path) as c:
        s = c.streams.video[0]
        dur = float(c.duration / av.time_base)
        out = []
        for t in np.linspace(0.05 * dur, 0.95 * dur, n):
            c.seek(int(t / s.time_base), stream=s, any_frame=False, backward=True)
            f = next(c.decode(s))
            im = f.to_image()
            out.append(np.asarray(im.resize((DISC_W, round(im.height * DISC_W / im.width)))))
        return out, dur, (s.width, s.height)


def find_panels(frames, V, names):
    """Boxes (in DISC_W coords) that repeatedly show clean card renders of different cards."""
    # A coarse pass in PCA space keeps the 14.7k-card matmul affordable over thousands of windows.
    mu = V.mean(0)
    _, _, vt = np.linalg.svd(V - mu, full_matrices=False)
    P = vt[:96].T
    Vp = (V - mu) @ P
    Vp /= np.linalg.norm(Vp, axis=1, keepdims=True)
    H = frames[0].shape[0]
    hits = []
    for fi, fr in enumerate(frames):
        for h in np.geomspace(0.11 * H, 0.52 * H, 9):
            f = VEC_H / h
            small = np.asarray(Image.fromarray(fr).resize((max(VEC_W, round(fr.shape[1] * f)),
                                                           max(VEC_H, round(fr.shape[0] * f)))),
                               dtype=np.float32)
            win = np.lib.stride_tricks.sliding_window_view(small, (VEC_H, VEC_W, 3))[::2, ::2, 0]
            gy, gx = win.shape[:2]
            X = win.reshape(gy * gx, -1)
            X = X - X.mean(1, keepdims=True)
            X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-6
            Xp = (X - mu) @ P
            Xp /= np.linalg.norm(Xp, axis=1, keepdims=True) + 1e-6
            coarse = (Xp @ Vp.T).max(1)
            for k in np.argsort(-coarse)[:5]:
                if coarse[k] < 0.6:
                    break
                y, x = (k // gx) * 2 / f, (k % gx) * 2 / f
                best = refine(fr, x, y, h, V)
                if best and best[0] >= PANEL_SIM:
                    hits.append((fi, best[1], names[best[2]], best[0]))
    # Cluster hits by box IoU. Panels idle on a card back between plays, so back hits count as
    # sightings. A panel needs a real card render, or a clean back in many frames: highlight boxes
    # that rarely show a card would otherwise be missed, and a sleeved deck pile on the table
    # never matches the clean back render that closely.
    panels = []
    for fi, box, card, sim in sorted(hits, key=lambda h: -h[3]):
        for p in panels:
            if iou(p["box"], box) > 0.5:
                p["frames"].add(fi)
                p["cards"].add(card)
                p["boxes"].append(box)
                break
        else:
            panels.append({"box": box, "frames": {fi}, "cards": {card}, "boxes": [box], "clean_backs": set()})
        if card == BACK and sim >= 0.85:
            next(p for p in panels if iou(p["box"], box) > 0.5 or p["box"] == box)["clean_backs"].add(fi)
    out = []
    for p in panels:
        real = p["cards"] - {BACK}
        if len(p["frames"]) >= 3 and (real or len(p["clean_backs"]) >= 5):
            out.append({"box": [float(v) for v in np.median(np.array(p["boxes"]), 0)],
                        "n_frames": len(p["frames"]), "n_cards": len(real)})
    return out


def refine(fr, x, y, h, V):
    best = None
    for dh in (0.92, 1.0, 1.08):
        hh = h * dh
        ww = hh * CARD_AR
        for dy in (-0.06, -0.03, 0, 0.03, 0.06):
            for dx in (-0.06, -0.03, 0, 0.03, 0.06):
                x0, y0 = x + dx * hh, y + dy * hh
                if x0 < 0 or y0 < 0 or x0 + ww > fr.shape[1] or y0 + hh > fr.shape[0]:
                    continue
                crop = fr[int(y0):int(y0 + hh), int(x0):int(x0 + ww)]
                s = V @ vec(crop)
                k = int(s.argmax())
                if best is None or s[k] > best[0]:
                    best = (float(s[k]), (x0, y0, x0 + ww, y0 + hh), k)
    return best


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def scan_events(path, panels, scale, V, names):
    """Label every panel at 1 fps; merge runs of the same card into events."""
    boxes = [[round(v * scale) for v in p["box"]] for p in panels]
    pw, ph = PANEL_PX
    # Keyframes are 4-7 s apart on YouTube DASH, too sparse for ~10 s spotlights, so decode
    # the full stream but let ffmpeg emit only the panel crops.
    chains = [f"[0:v]fps=1,crop={x1 - x0}:{y1 - y0}:{x0}:{y0},scale={pw}:{ph}[p{i}]"
              for i, (x0, y0, x1, y1) in enumerate(boxes)]
    stack = "".join(f"[p{i}]" for i in range(len(boxes)))
    fg = ";".join(chains) + (f";{stack}hstack=inputs={len(boxes)}[out]" if len(boxes) > 1 else "")
    out_label = "[out]" if len(boxes) > 1 else "[p0]"
    proc = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", path, "-filter_complex", fg,
                             "-map", out_label, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                            stdout=subprocess.PIPE)
    frame_bytes = pw * len(boxes) * ph * 3
    obs = [[] for _ in boxes]
    while True:
        buf = proc.stdout.read(frame_bytes)
        if len(buf) < frame_bytes:
            break
        arr = np.frombuffer(buf, np.uint8).reshape(ph, pw * len(boxes), 3)
        for i in range(len(boxes)):
            crop = arr[:, i * pw:(i + 1) * pw]
            q = vec(crop)
            sims = V @ q
            k = int(sims.argmax())
            thumb = np.asarray(Image.fromarray(crop).resize((VEC_W, VEC_H)), dtype=np.int16)
            obs[i].append((q, names[k] == BACK, float(sims[k]), thumb))
    proc.wait()
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, "ffmpeg panel scan")
    # Segment each panel's timeline where its pixels change, then label each segment once from its
    # mean vector. Per-second argmax flips between near-identical cards on darker highlight
    # renders (true matches ~0.65-0.8 on YCS 2023+ layouts), which broke same-label runs.
    events = []
    for i, ob in enumerate(obs):
        segs, cur = [], None
        for t, (q, is_back, sim, thumb) in enumerate(ob):
            content = not is_back and sim >= 0.5
            if cur and content and np.abs(thumb - cur["last"]).mean() < 15:
                cur["qs"].append(q)
                cur["end"] = t
                cur["last"] = thumb
                continue
            if cur:
                segs.append(cur)
            cur = {"start": t, "end": t, "qs": [q], "last": thumb} if content else None
        if cur:
            segs.append(cur)
        for sg in segs:
            if len(sg["qs"]) < 2:
                continue
            m = np.mean(sg["qs"], 0)
            sims = V @ (m / np.linalg.norm(m))
            k = int(sims.argmax())
            if names[k] != BACK and sims[k] >= SPOT_SIM:
                events.append({"panel": i, "card": names[k], "start": sg["start"], "end": sg["end"],
                               "sim": round(float(sims[k]), 3)})
    # Adjacent segments of the same card (split by a highlight animation) are one event.
    merged = []
    for e in sorted(events, key=lambda e: (e["panel"], e["start"])):
        if merged and merged[-1]["panel"] == e["panel"] and merged[-1]["card"] == e["card"] \
                and e["start"] - merged[-1]["end"] <= 3:
            merged[-1]["end"] = e["end"]
            merged[-1]["sim"] = max(merged[-1]["sim"], e["sim"])
        else:
            merged.append(e)
    return sorted(merged, key=lambda e: e["start"])


def windows(events, dur):
    w = []
    for e in events:
        a, b = max(0.0, e["start"] - args.pre), min(dur, e["end"] + args.post)
        if w and a <= w[-1][1] + 5:
            w[-1][1] = max(w[-1][1], b)
        else:
            w.append([a, b])
    return w


def encode(src, a, b, out):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{a:.2f}", "-to", f"{b:.2f}", "-i", src,
                    "-an", "-vf", "fps=30", "-c:v", "libx265", "-preset", "faster", "-crf", str(args.crf),
                    "-tag:v", "hvc1", "-x265-params", "log-level=error", out], check=True)


def free_gb(path):
    return shutil.disk_usage(path).free / 1e9


def process(vid, V, names, done_log):
    vdir = os.path.join(args.root, "clips", vid)
    tmp = os.path.join(args.root, "tmp")
    os.makedirs(vdir, exist_ok=True)
    os.makedirs(tmp, exist_ok=True)
    rec = {"id": vid, "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
    src = None
    try:
        t0 = time.time()
        src = args.local or download(vid, tmp)
        rec["download_s"] = round(time.time() - t0)
        frames, dur, (W, Hh) = sample_frames(src)
        rec.update(duration=round(dur), src_res=[W, Hh])
        panels = find_panels(frames, V, names)
        rec["panels"] = len(panels)
        if not panels:
            rec["status"] = "no_spotlight_panel"
            return rec
        scale = W / DISC_W
        events = scan_events(src, panels, scale, V, names)
        wins = windows(events, dur)
        clips = []
        for n, (a, b) in enumerate(wins):
            out = os.path.join(vdir, f"clip_{n:03d}.mp4")
            encode(src, a, b, out)
            clips.append({"file": os.path.basename(out), "src_start": round(a, 2), "src_end": round(b, 2)})
        meta = {"id": vid, "duration": dur, "src_res": [W, Hh],
                "panels": [{**p, "box_src": [v * scale for v in p["box"]]} for p in panels],
                "events": events, "clips": clips}
        with open(os.path.join(vdir, "meta.json"), "w") as fh:
            json.dump(meta, fh, indent=1)
        rec.update(status="ok", events=len(events), clips=len(clips),
                   kept_s=round(sum(c["src_end"] - c["src_start"] for c in clips)),
                   clip_mb=round(sum(os.path.getsize(os.path.join(vdir, c["file"])) for c in clips) / 1e6),
                   total_s=round(time.time() - t0))
        return rec
    except (subprocess.SubprocessError, av.error.FFmpegError, OSError, ValueError, StopIteration) as e:
        rec["status"] = f"error: {type(e).__name__}: {e}"[:300]
        return rec
    finally:
        if src and not args.local and not args.keep_source and os.path.exists(src):
            os.remove(src)
        done_log.write(json.dumps(rec) + "\n")
        done_log.flush()


def main():
    ids = list(args.ids)
    if args.ids_file:
        with open(args.ids_file) as fh:
            ids += [line.strip() for line in fh if line.strip()]
    if args.queue:
        with open(args.queue) as fh:
            ids += [r["id"] for r in map(json.loads, fh) if r.get("priority") == args.priority]
    log_path = os.path.join(args.root, "processed.jsonl")
    done = set()
    if os.path.exists(log_path):
        last = {}
        with open(log_path) as fh:
            for r in (json.loads(line) for line in fh if line.strip()):
                last[r["id"]] = r.get("status", "")
        # `st and`: the finally block logs rec whether or not a status was set, so an
        # exception outside the handled tuple leaves a status-less row. "" starts with
        # nothing, so such an id counted as done and no --retry-status could reach it again.
        done = {i for i, st in last.items()
                if st and not any(st.startswith(rs) for rs in args.retry_status)}
    ids = [i for i in dict.fromkeys(ids) if i not in done or args.local]
    if args.limit:
        ids = ids[:args.limit]
    V, names = load_db()
    with open(log_path, "a") as log:
        for vid in ids:
            if free_gb(args.root) < args.min_free_gb:
                print(f"STOP: under {args.min_free_gb} GB free", file=sys.stderr)
                break
            rec = process(vid, V, names, log)
            print(json.dumps(rec), flush=True)
            if "confirm you" in rec.get("status", "") or "429" in rec.get("status", ""):
                print("STOP: bot check / rate limit", file=sys.stderr)
                break


if __name__ == "__main__":
    main()
