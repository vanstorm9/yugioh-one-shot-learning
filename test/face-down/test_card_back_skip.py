"""python test/face-down/test_card_back_skip.py  (needs recordings/live_20261208_000505_clean.mp4)

card_back detections must come back as face-down without being embedded, so they cost no
frame budget and never get a card name (the playmat's printed zones were named "Raging Cloudian").
"""
import os
import sys

import cv2

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from recognize import CardRecognizer  # noqa: E402

rec = CardRecognizer(yolo_path="savedModels/detector_obb_round4.pt",
                     index_path="savedModels/dino_index_b4.faiss",
                     meta_path="savedModels/dino_meta_b4.json",
                     lora_checkpoint="savedModels/dino_lora_broadcast_r3.pth", whiten=True)
cap = cv2.VideoCapture("recordings/live_20261208_000505_clean.mp4")
cap.set(cv2.CAP_PROP_POS_FRAMES, 57 * 30 + 15)
frame = cap.read()[1]

res = rec.detector(frame, conf=rec.yolo_conf, verbose=False)
n_back = int((res[0].obb.cls == 1).sum())
embedded = []
extract = rec.extractor.extract_arrays
rec.extractor.extract_arrays = lambda crops: embedded.extend(crops) or extract(crops)

dets = rec.recognize(frame, res)
down = [d for d in dets if d.get("face_down")]
assert n_back > 0
assert len(down) == n_back, (len(down), n_back)
assert all(not d["show"] and not d["predictions"] for d in down)
assert len(embedded) == 2 * (len(dets) - n_back), (len(embedded), len(dets), n_back)
print(f"ok: {n_back} face-down not embedded, {len(dets) - n_back} fronts embedded")
