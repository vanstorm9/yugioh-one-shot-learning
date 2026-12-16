"""python test/false-positives/test_card_geometry.py

The detector boxes scoreboards, LP counters, "CARD HIGHLIGHT" banners, printed mat zones,
hands and players' faces with high confidence; retrieval then hands the nearest gallery card
to whatever it was given, so a banner reaches the display wearing a real card's name. No
single card can have those proportions, so geometry rejects them before they are embedded.

The second half runs only where the tournament mine is present: it is the part that pins the
band to measured data rather than to the constant it is checking.
"""
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from recognize import _card_shaped  # noqa: E402


def quad(long_, short, angle=0.0):
    """Corner order matches the detector's: edge 0-1 short, edge 1-2 long."""
    pts = np.float32([[0, 0], [short, 0], [short, long_], [0, long_]])
    c, s = math.cos(angle), math.sin(angle)
    return (pts - pts.mean(0)) @ np.float32([[c, -s], [s, c]]) + 200


# A real card: 59x86 mm. Upright, rotated, and foreshortened as perspective allows.
assert _card_shaped(quad(86, 59)), "upright card rejected"
assert _card_shaped(quad(86, 59, math.radians(37))), "rotated card rejected"
assert _card_shaped(quad(86 * 0.75, 59)), "foreshortened card rejected"
# Orientation must not matter: the quad can arrive with the long edge either way round.
assert _card_shaped(quad(59, 86)), "transposed card rejected"

# The shapes actually seen in the montage of implausible detections.
assert not _card_shaped(quad(300, 100)), "3:1 banner accepted"
assert not _card_shaped(quad(120, 118)), "square mat logo accepted"
assert not _card_shaped(quad(400, 60)), "LP counter strip accepted"
assert not _card_shaped(quad(10, 0.0)), "degenerate quad accepted"
print("ok: card proportions kept, banner/square/strip geometry rejected")

MINE = os.path.expanduser("~/data/yt_tournament/mined")
if not os.path.exists(os.path.join(MINE, "pseudo.jsonl")):
    print("skip: no tournament mine on this machine")
    sys.exit(0)

verified = {json.loads(l)["file"] for l in open(os.path.join(MINE, "pseudo.jsonl")) if l.strip()}
kept_verified = total_verified = kept_all = total_all = 0
for line in open(os.path.join(MINE, "crops.jsonl")):
    if not line.strip():
        continue
    r = json.loads(line)
    ok = _card_shaped(r["quad"])
    total_all += 1
    kept_all += ok
    if r["file"] in verified:
        total_verified += 1
        kept_verified += ok

recall = kept_verified / total_verified
dropped = 1 - kept_all / total_all
print(f"verified cards kept {100*recall:.2f}% ({kept_verified}/{total_verified}), "
      f"all detections dropped {100*dropped:.1f}%")
# Crops whose top-1 over the whole gallery agrees with the broadcast's own spotlight panel
# really are that card, so the filter must not be throwing them away.
assert recall >= 0.99, f"geometry filter drops real cards: only {100*recall:.2f}% kept"
# If it rejects almost nothing it is not buying any precision and should not be in the path.
assert dropped >= 0.05, f"geometry filter rejects almost nothing ({100*dropped:.1f}%)"
print("ok: filter keeps verified cards while rejecting a real share of detections")
