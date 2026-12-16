"""python test/face-down/test_flip_memory.py

A card back carries no identity, so the only honest name for a set card is the one it had
before it was turned. FlipMemory holds that across the turn; recognize_video's tracks cannot,
because they expire three frames after a detection stops matching and a hand turning a card
hides it for far longer.

What must hold: the name survives a long occlusion, it follows the card if it is nudged, it
is forgotten once the card has been gone longer than the window, and it never attaches to a
back somewhere else on the mat.
"""
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from recognize import FlipMemory  # noqa: E402

BOX = [100, 100, 200, 250]
PRED = {"card_name": "Battle-Ox-0-5053103", "score": 0.46}


def shifted(box, dx, dy):
    return [box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy]


# 1. The case this exists for: seen face-up, hidden by a hand for 60 frames, then a back.
m = FlipMemory(ttl_frames=150)
m.saw_face_up(BOX, PRED, 0)
assert m.recall(BOX, 60)["card_name"] == PRED["card_name"], "name lost across a 60-frame turn"

# 2. The three-frame track horizon that made this necessary: at that ttl the name is gone,
#    which is exactly the behaviour FlipMemory's longer window exists to replace.
short = FlipMemory(ttl_frames=3)
short.saw_face_up(BOX, PRED, 0)
assert short.recall(BOX, 60) is None, "ttl is not being honoured at all"

# 3. Beyond the window the card may well be a different one, so the name must go.
m = FlipMemory(ttl_frames=150)
m.saw_face_up(BOX, PRED, 0)
assert m.recall(BOX, 151) is None, "name outlived its window"

# 4. A back on the other side of the mat must not inherit it.
m = FlipMemory(ttl_frames=150)
m.saw_face_up(BOX, PRED, 0)
assert m.recall(shifted(BOX, 400, 0), 10) is None, "name attached to an unrelated position"

# 5. A set card nudged a little across many frames keeps its name: each recall re-centres the
#    slot, so small steps accumulate without the identity being dropped.
m = FlipMemory(ttl_frames=30)
m.saw_face_up(BOX, PRED, 0)
box = BOX
for f in range(10, 300, 10):
    box = shifted(box, 6, 0)
    got = m.recall(box, f)
    assert got is not None, f"name dropped while the card was being nudged (frame {f})"
assert box[0] > BOX[0] + 100, "test did not actually move the card far"

# 6. Being face-down for a long time is not forgetting: a set card can sit there all duel, so
#    continuous detection must keep it alive well past the raw window.
m = FlipMemory(ttl_frames=30)
m.saw_face_up(BOX, PRED, 0)
for f in range(20, 2000, 20):
    assert m.recall(BOX, f) is not None, f"continuously detected set card forgotten at {f}"

# 7. A new face-up card at the same position replaces the old name rather than stacking.
m = FlipMemory(ttl_frames=150)
m.saw_face_up(BOX, PRED, 0)
m.saw_face_up(BOX, {"card_name": "Dark-Magician-0-46986414", "score": 0.7}, 5)
assert m.recall(BOX, 10)["card_name"] == "Dark-Magician-0-46986414", "stale name survived"

# 8. Disabled means disabled: recognize_video passes flip_memory=0 as None, but a zero ttl
#    must not quietly carry anything either.
m = FlipMemory(ttl_frames=0)
m.saw_face_up(BOX, PRED, 0)
assert m.recall(BOX, 1) is None, "ttl 0 still carried a name"

print("ok: name survives the turn, follows the card, expires, and never jumps position")
