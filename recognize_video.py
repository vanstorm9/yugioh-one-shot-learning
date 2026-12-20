#!/usr/bin/env python3
"""
Video / webcam Yu-Gi-Oh card recognizer.

Runs the same YOLO + DINOv2 + FAISS pipeline as recognize.py on every frame
of a video file or live webcam stream.

Usage:
  python recognize_video.py --source 0                        # webcam
  python recognize_video.py --source video.mp4                # video file
  python recognize_video.py --source 0 --skip-frames 2        # infer every 3rd frame
  python recognize_video.py --source video.mp4 --save out.mp4
  python recognize_video.py --source 0 --lora-checkpoint savedModels/dino_lora_arcface.pth
"""

import argparse
import concurrent.futures
import json
import os
import queue
import signal
import threading
import time
import cv2
import numpy as np

from recognize import (CardRecognizer, YOLO_WEIGHTS, INDEX_PATH, META_PATH,
                       TOP_K, YOLO_CONF, LORA_CKPT, FlipMemory, _card_key, _iou)
import ar_overlay
from mat_baseline import MatBaseline


def parse_source(source_str):
    try:
        return int(source_str)
    except ValueError:
        return source_str


_renderer = None


def draw_ar(canvas, frame, detections, K, plane=None):
    global _renderer
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    n_cam = None if plane is None else plane.normal
    for d in detections:
        t = d.get("_track")
        if t is None or d.get("quad") is None:
            continue
        if not (d.get("show", True) and d["predictions"]):
            t.pop("pose", None)   # unshown cards may turn; redo the upright check when shown again
            continue
        ref = ar_overlay.art_crop(d["predictions"][0]["path"])
        if ref is None:
            continue
        pose = t.setdefault("pose", ar_overlay.CardPose())
        if pose.update(gray, d["quad"], K, n_cam, ref[0]) is None:
            continue
        pose.observe_flip(ar_overlay.flip_margin(frame, pose.q, ref[0]))
        glb = ar_overlay.model_path(d["predictions"][0]["card_name"])
        if glb is None:
            ar_overlay.draw_cutout(canvas, ref[1], pose.matrix(), K)
            continue
        if _renderer is None:
            _renderer = ar_overlay.ModelRenderer(frame.shape[1], frame.shape[0], K)
        _renderer.draw(canvas, glb, pose.matrix())


def _quads(res):
    if res.obb is not None:
        return res.obb.xyxyxyxy.cpu().numpy()
    x1, y1, x2, y2 = res.boxes.xyxy.cpu().numpy().T
    return np.stack([np.stack([x1, y1], 1), np.stack([x2, y1], 1),
                     np.stack([x2, y2], 1), np.stack([x1, y2], 1)], 1)


def main():
    ap = argparse.ArgumentParser(description="Yu-Gi-Oh video/webcam card recognizer")
    ap.add_argument("--source",          default="0",          help="Video file path or webcam index (default: 0)")
    ap.add_argument("--yolo",            default=YOLO_WEIGHTS, help="YOLO weights path")
    ap.add_argument("--index",           default=INDEX_PATH,   help="FAISS index path")
    ap.add_argument("--meta",            default=META_PATH,    help="Metadata JSON path")
    ap.add_argument("--top-k",    type=int, default=TOP_K,     help="Predictions per card")
    ap.add_argument("--yolo-conf", type=float, default=YOLO_CONF, help="YOLO confidence threshold")
    ap.add_argument("--skip-frames", type=int, default=2,
                    help="Run inference every N+1 frames, reuse last result in between (default: 2)")
    ap.add_argument("--min-score",  type=float, default=0.0,
                    help="Extra absolute-similarity floor on top of the calibrated "
                         "gate. Off by default: absolute similarity is "
                         "embedding-specific (ArcFace puts everything near 0.99), "
                         "which is what the per-index calibration exists to avoid.")
    ap.add_argument("--tta-copies",  type=int, default=0,
                    help="Augmented copies to average per embedding (0=off, the measured best)")
    ap.add_argument("--rerank-k",    type=int, default=10,
                    help="k for reciprocal re-ranking (0=off, default 10)")
    ap.add_argument("--save",            default="recognize_output.mp4", help="Save annotated video to this path")
    ap.add_argument("--lora-checkpoint", default=LORA_CKPT,
                    help="LoRA checkpoint matching --index. Pass '' for the frozen "
                         "base model, and point --index/--meta at the base index too.")
    ap.add_argument("--hold", type=int, default=10,
                    help="Frames a confident label stays valid for a gated detection of the "
                         "same card, if it is still in that detection's top-k (0=off)")
    ap.add_argument("--lock", action="store_true",
                    help="Keep a track's confident label for the rest of the track, even when the "
                         "card drops out of that frame's top-k")
    ap.add_argument("--show-confirm", type=int, default=2,
                    help="Consecutive agreeing confident reads before a new name is shown (1=off)")
    ap.add_argument("--lock-confirm", type=int, default=3,
                    help="Agreeing confident reads a track needs before --lock holds its label")
    ap.add_argument("--flip-memory", type=int, default=150,
                    help="Frames a card's name survives at its position after it is turned "
                         "face-down, so a set card keeps the name it had face-up (0=off). "
                         "Shown greyed and prefixed '?', because the frame cannot confirm it")
    ap.add_argument("--log-json", help="Write each frame's displayed detections here")
    ap.add_argument("--frame-budget-ms", type=float, default=60,
                    help="Recognition time per frame to stay within (0=off); cards beyond it "
                         "reuse their last embedding, round-robin")
    ap.add_argument("--ocr", choices=["on", "off"], default="off",
                    help="Title OCR. Off by default: at the current gate it changed no video "
                         "outcome while costing ~70%% of frame time; re-check after a gate retune")
    ap.add_argument("--ar", action="store_true",
                    help="Stand the recognised monster's art (or ar_models/<passcode>.glb) on the card")
    ap.add_argument("--ar-hfov", type=float, default=70.0,
                    help="Camera horizontal field of view in degrees, for the AR pose")
    ap.add_argument("--ar-plane", action="store_true",
                    help="Take card tilt from the playmat plane rather than from each card's quad. "
                         "Off by default: it needs real intrinsics, because which plane the mat "
                         "homography decomposes to depends on --ar-hfov (see EXPERIMENTS.md)")
    # On by default: every ArcFace checkpoint ships only a .whiten.calib.json, so running without
    # this fell through to DEFAULT_CALIB, whose margin>=0.027 leg a correct ArcFace top-1 cannot
    # satisfy (it measures 0.0074). Measured over 600 tournament detections, that dropped the
    # share of detected cards actually named from 95.2% to 23.6%.
    ap.add_argument("--whiten", action="store_true", default=True,
                    help="PCA-whiten gallery and queries; gate from <index>.whiten.calib.json. "
                         "On by default. --no-whiten restores the raw embedding, which needs a "
                         "plain <index>.calib.json or it falls back to frozen-DINOv2 thresholds.")
    ap.add_argument("--no-whiten", dest="whiten", action="store_false",
                    help="Disable PCA whitening (see --whiten)")
    ap.add_argument("--mat-baseline", choices=["on", "off"], default="on",
                    help="Learn the empty playmat (auto, or press 'b') and drop detections of its "
                         "printed card zones while they still look empty")
    args = ap.parse_args()

    recognizer = CardRecognizer(
        yolo_path       = args.yolo,
        index_path      = args.index,
        meta_path       = args.meta,
        lora_checkpoint = args.lora_checkpoint or None,
        top_k           = args.top_k,
        yolo_conf       = args.yolo_conf,
        tta_copies      = args.tta_copies,
        rerank_k        = args.rerank_k,
        whiten          = args.whiten,
        use_title_ocr   = args.ocr == "on",
        ocr_memory_frames = 3,
        frame_budget_ms = args.frame_budget_ms,
    )

    if args.ar and recognizer.detector.task != "obb":
        ap.error("--ar needs card corners: pass an OBB detector, e.g. --yolo savedModels/detector_obb_round4.pt")

    source = parse_source(args.source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {args.source}")

    fps_in  = cap.get(cv2.CAP_PROP_FPS) or 30
    w       = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Webcams report a rate that is simply wrong through AVFoundation: the built-in
    # camera claims 5 fps while delivering 26, the C920 claims 15 while delivering
    # 30. Only saved-video metadata depends on this, but a bogus value makes
    # recordings play back 5x slow and misleads any later timing analysis (it made
    # test-vid/*.mp4 look like 200ms frames when they are ~38ms).
    if isinstance(source, int) and fps_in < 20:
        fps_in = 30.0

    writer       = None
    writer_clean = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.save, fourcc, fps_in, (w, h))
        base, ext = os.path.splitext(args.save)
        clean_path = base + "_clean" + ext
        writer_clean = cv2.VideoWriter(clean_path, fourcc, fps_in, (w, h))

        # 1080p MP4 encoding costs ~12 ms a frame, so it runs off the main loop.
        write_q = queue.Queue(maxsize=8)

        def write_frames():
            while (item := write_q.get()) is not None:
                writer.write(item[0])
                writer_clean.write(item[1])

        write_thread = threading.Thread(target=write_frames, daemon=True)
        write_thread.start()

    detections   = []
    tracks       = []
    flip_mem     = FlipMemory(args.flip_memory) if args.flip_memory else None
    K            = ar_overlay.intrinsics(w, h, args.ar_hfov)
    frame_log    = []
    frame_idx    = 0
    fps_display  = 0.0
    t_fps        = time.perf_counter()
    fps_counter  = 0

    # Capture and detection run on their own thread (CPU) while the main loop
    # embeds the previous frame (GPU). A live camera keeps only the newest
    # frame so a slow iteration never queues up latency; a file drops nothing.
    live = isinstance(source, int)
    frames_q = queue.Queue(maxsize=1 if live else 2)
    mat = MatBaseline() if args.mat_baseline == "on" else None
    mat_pool = concurrent.futures.ThreadPoolExecutor(1)
    # The mat doubles as the AR ground plane: it is what tells a card how it is tilted.
    plane = ar_overlay.MatPlane() if (args.ar and args.ar_plane and mat is not None) else None

    def produce():
        while True:
            ret, frame = cap.read()
            if not ret:
                frames_q.put(None)
                return
            # Registering to the mat needs no detections, so it overlaps the detector.
            mat_reg = mat_pool.submit(mat.register, frame) if mat is not None else None
            res = recognizer.detector(frame, conf=recognizer.yolo_conf, verbose=False)
            reg = mat_reg.result() if mat_reg is not None else None
            if mat is not None and len(res[0]):
                r = res[0]
                cls = (r.obb if r.obb is not None else r.boxes).cls.cpu().numpy()
                quads = _quads(r)
                n_backs = int(sum(r.names[int(c)] == "card_back" for c in cls))
                on_mat = mat.update(frame, quads, n_backs, reg)
                if on_mat.any():
                    res = [r[~on_mat]]
            item = (frame, res, reg)
            if live and frames_q.full():
                try:
                    frames_q.get_nowait()
                except queue.Empty:
                    pass
            frames_q.put(item)

    threading.Thread(target=produce, daemon=True).start()
    print("Press 'q' to quit.")

    # Ctrl-C / kill must still reach the cleanup below: an unfinalised MP4 has no moov atom.
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())

    while not stop.is_set():
        item = frames_q.get()
        if item is None:
            break
        frame, yolo_res, mat_reg = item

        # Run inference on every (skip_frames+1)-th frame
        if frame_idx % (args.skip_frames + 1) == 0:
            # The recognizer's calibrated gate (per-index signal + threshold,
            # plus the OCR rescue arm) decides what is displayable; annotate()
            # draws gated detections as a "hold steady" hint.
            detections = [d for d in recognizer.recognize(frame, yolo_res)
                          if not d.get("show", True)
                          or (d["predictions"]
                              and d["predictions"][0]["score"] >= args.min_score)]
            # Blurry frames of a card that was just identified often still rank it
            # top-3 at low similarity; reuse that label rather than flicker to "unclear".
            for d in detections:
                if d.get("face_down"):
                    # Kept out of `tracks` deliberately: a back claiming a face-up card's track
                    # would overwrite its box, and the name it needs now lives in flip_mem,
                    # which outlives a track by design.
                    if flip_mem is not None:
                        believed = flip_mem.recall(d["box"], frame_idx)
                        if believed is not None:
                            d["believed"] = believed
                    continue
                t = max((t for t in tracks if frame_idx - t["seen"] <= 3),
                        key=lambda t: _iou(t["box"], d["box"]), default=None)
                if t is None or _iou(t["box"], d["box"]) <= 0.3:
                    t = {"label": None, "label_f": -1}
                    tracks.append(t)
                t["box"], t["seen"] = d["box"], frame_idx
                d["_track"] = t
                keys = [_card_key(p["card_name"]) for p in d["predictions"]]
                # A name is shown only after --show-confirm consecutive confident reads agree:
                # every remaining wrong name on the test videos was a 1-3 frame blip.
                if d.get("show", True) and keys:
                    # A reused (budget-cached) embedding repeats the last read, so it is no evidence.
                    if d.get("fresh", True):
                        t["sn"] = t.get("sn", 0) + 1 if t.get("scand") == keys[0] else 1
                        t["scand"] = keys[0]
                    if t.get("sn", 0) < args.show_confirm:
                        d["show"], d["gate"] = False, "confirming"
                        continue
                if d.get("show", True) and keys:
                    t["label"], t["label_f"] = keys[0], frame_idx
                    # A lock latches only after --lock-confirm agreeing confident reads: one
                    # confident misread otherwise held a wrong name for 445 frames live.
                    t["n"] = t.get("n", 0) + 1 if t.get("cand") == keys[0] else 1
                    t["cand"] = keys[0]
                    if t["n"] >= args.lock_confirm:
                        t["pred"] = dict(d["predictions"][0])
                    elif t.get("pred") and _card_key(t["pred"]["card_name"]) != keys[0]:
                        t["pred"] = None
                elif t["label"] in keys and frame_idx - t["label_f"] <= args.hold:
                    d["predictions"].insert(0, d["predictions"].pop(keys.index(t["label"])))
                    d["show"], d["gate"] = True, "track"
                elif args.lock and t.get("pred") and keys:
                    # Lock-on: the card was named confidently earlier in this unbroken track. A swap
                    # breaks the track (the card leaves the box) or is overridden by a confident read.
                    d["predictions"].insert(0, t["pred"])
                    d["show"], d["gate"] = True, "lock"
            tracks = [t for t in tracks if frame_idx - t["seen"] <= 3]
            if flip_mem is not None:
                # Only a lock-confirmed identity is worth carrying. Recording every displayed
                # read instead let one confident misread stamp itself onto every back at that
                # position: on live_20261214_223111 that put "Gearbreed" -- a card not in the
                # duel at all -- onto 11 face-down cards. A back cannot refute a name, so the
                # bar to acquire one has to be higher than for a card that is still visible.
                for d in detections:
                    t = d.get("_track")
                    if not d.get("face_down") and t is not None and t.get("pred"):
                        flip_mem.saw_face_up(d["box"], t["pred"], frame_idx)

        annotated = recognizer.annotate(frame, detections, show_score=True)
        if args.ar:
            if plane is not None and mat_reg is not None:
                small, s, H = mat_reg
                quads = [np.float32(d["quad"]) * s for d in detections
                         if d.get("quad") is not None and d.get("show", True)]
                plane.observe(H, ar_overlay.intrinsics(small.shape[1], small.shape[0],
                                                       args.ar_hfov),
                              np.concatenate(quads) if quads else None)
            draw_ar(annotated, frame, detections, K, plane)

        # FPS overlay
        fps_counter += 1
        elapsed = time.perf_counter() - t_fps
        if elapsed >= 0.5:
            fps_display = fps_counter / elapsed
            fps_counter = 0
            t_fps = time.perf_counter()

        cv2.putText(annotated, f"FPS: {fps_display:.1f}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 80), 2, cv2.LINE_AA)
        n_shown = sum(1 for d in detections if d.get("show", True))
        n_down = sum(1 for d in detections if d.get("face_down"))
        n_gated = len(detections) - n_shown - n_down
        n_believed = sum(1 for d in detections if d.get("believed"))
        cv2.putText(annotated, f"Cards: {n_shown}" +
                    (f"  (+{n_gated} unclear)" if n_gated else "") +
                    (f"  ({n_down} face-down"
                     + (f", {n_believed} remembered)" if n_believed else ")") if n_down else ""),
                    (10, 56),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 80), 2, cv2.LINE_AA)

        if mat is not None:
            cv2.putText(annotated, ("Mat: learning - pan over the empty mat" if mat.learning else
                         "Mat: learned (b to relearn)") if mat.ready else "Mat: show the empty playmat", (10, 84),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 80), 2, cv2.LINE_AA)

        if writer:
            write_q.put((annotated, frame))
        if args.log_json:
            frame_log.append(
                [{"box": d["box"], "label": d["predictions"][0]["card_name"],
                  "sim": d["sim"], "gate": d.get("gate")}
                 for d in detections if d.get("show", True) and d["predictions"]]
                # Carried names are logged too, but flagged: a reader counting recognitions
                # must not mistake a belief about a back for a card that was actually read.
                + [{"box": d["box"], "label": d["believed"]["card_name"], "sim": 0.0,
                    "gate": "flip-belief", "face_down": True}
                   for d in detections if d.get("believed")])

        cv2.imshow("YuGiOh Recognizer", annotated)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("b") and mat is not None:
            mat.reset()

        frame_idx += 1

    cap.release()
    if args.log_json:
        with open(args.log_json, "w") as f:
            json.dump(frame_log, f)
    if writer:
        write_q.put(None)
        write_thread.join()
        writer.release()
        print(f"Saved annotated video to {args.save}")
    if writer_clean:
        writer_clean.release()
        print(f"Saved clean video to {clean_path}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
