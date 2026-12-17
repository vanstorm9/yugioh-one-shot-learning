#!/usr/bin/env python3
"""
Live progress bars for mine_frames.py runs.

mine_frames.py appends to <out>/crops.jsonl and prints nothing until a video finishes, so a long
multi-video run looks hung. This reads the jsonl tails and renders a bar per video.

Progress is footage-time based: the fraction of each video's duration already sampled. Durations
come from the ingest log (processed.jsonl); a video missing there is shown without a bar.

Only bytes appended since the last refresh are parsed, so the cost does not grow with the file.

Usage:
  python3 tools/mine_progress.py                      # auto-discover mined_frames* under the root
  python3 tools/mine_progress.py --once               # single snapshot, no clear-screen
  python3 tools/mine_progress.py --dir A --dir B
"""
import argparse
import json
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=os.path.expanduser("~/data/yt_tournament"))
ap.add_argument("--dir", action="append", default=[], help="explicit out dir; repeat")
ap.add_argument("--interval", type=float, default=5.0)
ap.add_argument("--once", action="store_true", help="print one snapshot and exit")
a = ap.parse_args()

dirs = a.dir or sorted(
    os.path.join(a.root, d) for d in os.listdir(a.root)
    if d.startswith("mined_frames") and os.path.isdir(os.path.join(a.root, d))
)
if not dirs:
    raise SystemExit(f"no mined_frames* dirs under {a.root}")

durations = {}
plog = os.path.join(a.root, "processed.jsonl")
if os.path.exists(plog):
    for line in open(plog):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("duration"):
            durations[r["id"]] = float(r["duration"])

# vid -> {crops, t}; dir -> byte offset already parsed; vid -> deque of (wall, footage_t) samples
stats, offsets, history = {}, {d: 0 for d in dirs}, {}

# mine_frames.py flushes in 200-row batches, so consecutive refreshes see a whole batch or nothing
# and a refresh-to-refresh rate swings wildly. Measure over a trailing window instead.
RATE_WINDOW = 90.0


def refresh():
    for d in dirs:
        path = os.path.join(d, "crops.jsonl")
        if not os.path.exists(path):
            continue
        size = os.path.getsize(path)
        if size <= offsets[d]:
            continue
        with open(path, "rb") as fh:
            fh.seek(offsets[d])
            buf = fh.read(size - offsets[d])
        # a batch append can land mid-line; keep the remainder for next time
        cut = buf.rfind(b"\n") + 1
        offsets[d] += cut
        for line in buf[:cut].splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            s = stats.setdefault(r["id"], {"crops": 0, "t": 0.0})
            s["crops"] += 1
            s["t"] = max(s["t"], r["t"])


def bar(frac, width=28):
    frac = max(0.0, min(1.0, frac))
    n = int(round(frac * width))
    return "\u2588" * n + "\u2591" * (width - n)


def human(sec):
    if sec >= 3600:
        return f"{sec / 3600:.1f}h"
    return f"{sec / 60:.0f}m"


def render():
    now = time.time()
    lines, tot_done, tot_dur, tot_crops, etas = [], 0.0, 0.0, 0, []
    for vid in sorted(stats):
        s = stats[vid]
        dur = durations.get(vid)
        h = history.setdefault(vid, [])
        h.append((now, s["t"]))
        # keep one sample older than the window so short runs still have a baseline
        while len(h) > 2 and h[1][0] < now - RATE_WINDOW:
            h.pop(0)
        rate = None
        if len(h) > 1 and now - h[0][0] > 0:
            rate = (s["t"] - h[0][1]) / (now - h[0][0])
        tot_crops += s["crops"]
        if dur:
            tot_done += min(s["t"], dur)
            tot_dur += dur
        seg = f"{vid:<14}"
        if dur:
            seg += f"[{bar(s['t'] / dur)}] {100 * s['t'] / dur:5.1f}%"
        else:
            seg += f"[{'?' * 28}]   ?  "
        seg += f" {s['crops']:>7,} crops"
        if dur and s["t"] >= dur - 30:
            seg += "   done"
        elif rate and rate > 0.5:
            seg += f"  {rate:5.1f}x"
            if dur:
                eta = (dur - s["t"]) / rate
                etas.append(eta)
                seg += f"  eta {human(eta):>5}"
        else:
            seg += "        "
        lines.append(seg)
    if tot_dur:
        head = (f"TOTAL         [{bar(tot_done / tot_dur)}] {100 * tot_done / tot_dur:5.1f}%"
                f" {tot_crops:>7,} crops")
        if etas:
            head += f"  all done in ~{human(max(etas))}"
        lines.append("")
        lines.append(head)
    return "\n".join(lines)


refresh()
if a.once:
    print(render())
    sys.exit(0)

# seed rates so the first frame can show a rate rather than blanks
render()
try:
    while True:
        time.sleep(a.interval)
        refresh()
        out = render()
        sys.stdout.write("\033[2J\033[H")
        sys.stdout.write(f"mine_frames progress  ({time.strftime('%H:%M:%S')})\n\n{out}\n")
        sys.stdout.flush()
except KeyboardInterrupt:
    pass
