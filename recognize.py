#!/usr/bin/env python3
"""
Full two-stage card recognition pipeline.

  Stage 1 — YOLO detects every card bounding box in the photo.
  Stage 2 — For each crop: DINOv2 embedding → FAISS cosine search → top-K card names.

Usage:
  python recognize.py photo.jpg
  python recognize.py photo.jpg --top-k 3 --save result.jpg
  python recognize.py photo.jpg --lora-checkpoint savedModels/dino_lora_arcface.pth
"""

import os
import time
import json
import random
import argparse
import numpy as np
import cv2
from PIL import Image, ImageEnhance

from yugioh_utils import DINOv2Extractor, imgArrayToRGBTensor
import title_ocr
import faiss


def _conf_signals(sims):
    """
    Confidence signals from a descending list of per-card similarities.

    `sim` and `margin` are absolute and therefore embedding-specific: ArcFace
    crushes similarities toward 1.0, so a correct answer sits at sim 0.996 /
    margin 0.0074 where the frozen backbone gives 0.908 / 0.0779.  The rest are
    scale-free, normalised by the spread of the candidate list.

    Which one to gate on is a property of the embedding, not a universal choice.
    Measured AUC for predicting a correct top-1:

        signal       frozen   arcface
        sim           0.966     0.974
        margin        0.995     0.895
        gap_ratio     0.965     0.872
        softmax_p     0.976     0.911

    ArcFace compresses the neighbourhood, which destroys every margin-based
    signal but leaves `sim` usable — hence the per-index calibration sidecar.
    """
    s = np.asarray(sims, dtype=float)
    s1 = float(s[0])
    s2 = float(s[1]) if len(s) > 1 else 0.0
    sK = float(s[-1])
    spread = max(1e-9, s1 - sK)
    tail = s[1:] if len(s) > 1 else np.array([0.0])
    sd = max(1e-9, float(tail.std()))
    z = (s - s1) / sd
    p = np.exp(z - z.max())
    p = p / p.sum()
    return {
        "sim":       s1,
        "margin":    s1 - s2,
        "gap_ratio": (s1 - s2) / spread,
        "margin_z":  (s1 - s2) / sd,
        "softmax_p": float(p[0]),
    }


# Used when an index has no calibration sidecar. These are the frozen-DINOv2
# values; they are wrong for a fine-tuned embedding, which is the whole reason
# calibration is stored per index.
#
# `conditions` is a conjunction: every entry must pass. A conjunction matters for
# the frozen embedding, where `sim` rejects "nothing looks like this" and
# `margin` rejects "many things look equally like this" — together they gave
# 52.6% precision on real video where either alone gave under 10%.
DEFAULT_CALIB = {
    "conditions": [{"signal": "sim", "threshold": 0.70},
                   {"signal": "margin", "threshold": 0.027}],
    "alpha": 0.6,
}


def load_calibration(index_path):
    """
    Read `<index_path>.calib.json` if present.

    Calibration belongs to the index because it depends on the embedding that
    built it. Cross-validated precision for the shipped values is ~97%, not the
    100% that fitting in-sample suggests.
    """
    side = str(index_path) + ".calib.json"
    calib = dict(DEFAULT_CALIB)
    if os.path.exists(side):
        try:
            with open(side) as f:
                c = json.load(f)
            # Accept the single-signal shorthand as well as an explicit conjunction
            if "conditions" not in c and "signal" in c:
                c = {**c, "conditions": [{"signal": c["signal"],
                                          "threshold": c["threshold"]}]}
            calib.update(c)
        except Exception as e:
            print(f"  Warning: unreadable calibration {side}: {e}")
    else:
        # Falling back here is silent and looks exactly like a model that cannot recognise
        # anything: DEFAULT_CALIB wants sim >= 0.70 where real footage measures ~0.21 median,
        # so nearly every detection abstains. b8/b9/b10 carry only a .whiten sidecar, so any
        # run of them without --whiten lands here with the frozen-DINOv2 gate.
        alt = str(index_path) + ".whiten.calib.json"
        hint = ("" if str(index_path).endswith(".whiten") or not os.path.exists(alt)
                else f"\n  A calibrated gate exists at {alt} -- pass --whiten to use it.")
        print(f"  Warning: no calibration at {side}; using DEFAULT_CALIB "
              f"(frozen-DINOv2 sim>=0.70 AND margin>=0.027), which is wrong for a "
              f"fine-tuned embedding and will abstain on almost every card.{hint}")
    return calib


# A Yu-Gi-Oh card is 59x86 mm, so a rectified one is 1.457 long/short. Measured over the
# 2,696 pseudo-labelled tournament crops -- ones whose top-1 over the whole gallery agrees
# with the broadcast's own spotlight, so they really are that card -- the ratio sits at 1.46
# median, 1.15 at p1 and 1.66 at p99; perspective only ever foreshortens it. Outside this
# band keeps 99.5% of those verified cards while dropping 9.2% of all detections: scoreboards,
# LP counters, "CARD HIGHLIGHT" banners, printed mat zones, hands and players' faces, which
# the detector boxes confidently and which then reach the display with a borrowed label.
_ASPECT_MIN, _ASPECT_MAX = 1.05, 1.95


def _card_shaped(quad):
    """Reject a detection whose rectified proportions no single card can have."""
    q = np.float32(quad)
    e1 = np.linalg.norm(q[0] - q[1])
    e2 = np.linalg.norm(q[1] - q[2])
    short, long_ = min(e1, e2), max(e1, e2)
    if short < 1:
        return False
    return _ASPECT_MIN <= long_ / short <= _ASPECT_MAX


# Minimum |upright_score| to act on. Below it the card's top is genuinely unreadable (the disc
# is 0.9% of the card by area and the rules panel washes out), so leaving the crop alone beats
# guessing: 81% of mined crops clear this, and broadcast_aug's ROT180_P covers the rest.
ORIENT_MARGIN = 0.04


def upright_score(card_bgr):
    """>0 if a rectified card is upright, <0 if rotated 180. Magnitude is confidence.

    A detector quad says nothing about which end is the top, so a card seen from across the
    table rectifies upside down -- 45-48% of the YouTube mine does. Two cues vote, both cheap
    and both measured on a card whose borders are already known:

      * the attribute/spell disc at the top-right of the name bar (brightest thing in that band),
      * the rules panel in the lower third, which is a large uniform bright region.

    The panel is read through a heavy blur on purpose: at crop resolution its fine print
    aliases into high-frequency texture, which is what makes a sharpness-based reading of it
    point the wrong way. Together they are 99.3% accurate on gallery scans, which are upright
    by construction, against 91.7% for reading the disc's hue (test/attribute-symbol).
    """
    g = cv2.cvtColor(cv2.resize(card_bgr, (100, 146), interpolation=cv2.INTER_AREA),
                     cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    disc = (np.percentile(g[6:22, 78:96], 90) / (g[6:22, :].mean() + 1e-6)
            - np.percentile(g[124:140, 4:22], 90) / (g[124:140, :].mean() + 1e-6))
    s = cv2.GaussianBlur(g, (0, 0), 3.0)
    panel = s[100:134, :].mean() - s[12:46, :].mean()
    return float(disc + 0.5 * panel)


def _rectify(img_bgr, quad):
    """Warp an oriented-box quad to an upright portrait crop (long side vertical)."""
    q = np.float32(quad)
    x, y = q[:, 0], q[:, 1]
    if np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) < 0:   # keep it unmirrored
        q = q[::-1]
    if np.linalg.norm(q[0] - q[1]) > np.linalg.norm(q[1] - q[2]):
        q = np.roll(q, -1, axis=0)
    w = int(round(np.linalg.norm(q[0] - q[1])))
    h = int(round(np.linalg.norm(q[1] - q[2])))
    dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    out = cv2.warpPerspective(img_bgr, cv2.getPerspectiveTransform(q, dst), (max(w, 1), max(h, 1)))
    # The quad fixes the card's edges but not its top, so turn it the right way up.
    if upright_score(out) < -ORIENT_MARGIN:
        out = cv2.rotate(out, cv2.ROTATE_180)
    return out


def gallery_sha256(index, meta):
    """Fingerprint of the gallery a re-rank table was built from."""
    import hashlib
    h = hashlib.sha256(index.reconstruct_n(0, index.ntotal).tobytes())
    h.update("\n".join(m["card_name"] for m in meta).encode())
    return h.hexdigest()


def _iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class FlipMemory:
    """
    Carries a card's name across the moment it is turned face-down.

    A card back is not identifiable: every Yu-Gi-Oh back is the same picture, which is the
    point of setting a card. The only honest source of a face-down card's name is having
    watched it before it was turned, so this keeps position and identity and lets a later
    card_back detection at that position reclaim them.

    recognize_video's own tracks cannot do this. They are dropped three frames after a
    detection stops matching, and the hand that turns a card hides it for far longer -- the
    camera move in live_20261214_223111 drops every detection for ~60 frames. Hence a
    separate store with a much longer time-to-live.

    The result is always a belief, never a reading: nothing in the frame supports it, and a
    player may put a different card down in the same place. Callers must mark it as such.
    """

    def __init__(self, ttl_frames=150, min_iou=0.4):
        self.ttl = ttl_frames
        self.min_iou = min_iou
        self._slots = []

    def saw_face_up(self, box, pred, frame_idx):
        """Record, or refresh, the card just identified face-up at this position."""
        slot = self._match(box, frame_idx)
        if slot is None:
            slot = {}
            self._slots.append(slot)
        slot.update(box=list(box), pred=dict(pred), frame=frame_idx, face_up=frame_idx)

    def recall(self, box, frame_idx):
        """Name last seen face-up at this position, or None. Keeps the slot alive."""
        slot = self._match(box, frame_idx)
        if slot is None:
            return None
        # A card that is still being detected has not gone anywhere, so follow it rather than
        # time it out: a set card can sit on the mat for the rest of the duel.
        slot["box"], slot["frame"] = list(box), frame_idx
        return dict(slot["pred"])

    def _match(self, box, frame_idx):
        self._slots = [s for s in self._slots if frame_idx - s["frame"] <= self.ttl]
        best = max(self._slots, key=lambda s: _iou(s["box"], box), default=None)
        if best is None or _iou(best["box"], box) < self.min_iou:
            return None
        return best


def _card_key(card_folder):
    """'Arcana-Knight-Joker-0-6150044' -> 'arcana-knight-joker' (variant-agnostic)"""
    parts = card_folder.split("-")
    while parts and parts[-1].isdigit():
        parts.pop()
    return "-".join(parts).lower()

# ---------------------------------------------------------------------------
# Defaults — override via CLI or CardRecognizer constructor
# ---------------------------------------------------------------------------
YOLO_WEIGHTS = "./savedModels/detector_yolov8n_v2.pt"
# The LoRA/ArcFace index measured strictly better once calibrated: identical
# coverage (37/52 shown) but 37 correct versus 35, and 5/5 rather than 3/5 on the
# blurry video crops. Frozen-base equivalents are kept alongside for A/B:
#   savedModels/dino_index_base.faiss  +  dino_meta_base.json
INDEX_PATH   = "./savedModels/dino_index_lora.faiss"
META_PATH    = "./savedModels/dino_meta_lora.json"
LORA_CKPT    = "./savedModels/dino_lora_holdout.pth"
# 0.15 over-detected badly on real footage: 3.4 card-fronts/frame and >2 boxes
# in 64% of frames on a 1-2 card scene.  0.50 keeps partially-occluded cards
# while cutting spurious boxes (measured sweep in the notes below):
#   conf  fronts/frame  frames with >2 fronts
#   0.15      3.41              64%
#   0.50      2.06              33%
#   0.80      1.19               1%
YOLO_CONF    = 0.50
TOP_K        = 3      # top predictions to return per card


# ---------------------------------------------------------------------------
# Main recognizer class
# ---------------------------------------------------------------------------

class CardRecognizer:
    """
    Loads all three models once and exposes a `recognize(image)` method.

    Parameters
    ----------
    yolo_path        : path to YOLOv8 best.pt
    index_path       : path to FAISS index
    meta_path        : path to dino_meta.json
    device           : torch device string (auto-detected if None)
    lora_checkpoint  : optional LoRA fine-tune checkpoint from finetune_arcface.py
    top_k            : predictions to return per detected card
    yolo_conf        : YOLO detection confidence threshold
    """

    def __init__(
        self,
        yolo_path       = YOLO_WEIGHTS,
        index_path      = INDEX_PATH,
        meta_path       = META_PATH,
        device          = None,
        lora_checkpoint = LORA_CKPT,
        top_k           = TOP_K,
        yolo_conf       = YOLO_CONF,
        tta_copies      = 0,
        rerank_k        = 10,
        use_title_ocr   = True,
        title_alpha     = None,
        ocr_candidates  = 20,
        ocr_skip_gap_ratio = 0.60,   # skip OCR when retrieval is this decisive
        gate_enabled    = True,
        gate_conditions = None,   # None -> take from the index's calibration
        whiten          = False,
        ocr_memory_frames = 0,    # video only: reuse title reads per card position
        frame_budget_ms = 0,      # video only: cap per-frame embedding to fit this
    ):
        from ultralytics import YOLO

        print("Loading YOLO detector...")
        self.detector = YOLO(yolo_path)

        print("Loading FAISS index...")
        self.index = faiss.read_index(index_path)
        with open(meta_path) as f:
            self.meta = json.load(f)
        print(f"  Index ready: {self.index.ntotal} vectors")
        # PCA-whitening (eval_whiten.py, d=768 p=0.5) re-inflates the axes ArcFace
        # squashed; it must run before torch loads, since faiss after torch segfaults on macOS.
        self.whiten_W = None
        if whiten:
            vec = self.index.reconstruct_n(0, self.index.ntotal)
            fit = vec[np.random.default_rng(0).choice(len(vec), min(40000, len(vec)), replace=False)]
            self.whiten_mean = fit.mean(axis=0, dtype=np.float64)
            val, U = np.linalg.eigh(np.cov((fit - self.whiten_mean).T))
            self.whiten_W = (U / np.sqrt(val + 1e-6)).astype(np.float32)
            self.index = faiss.IndexFlatIP(vec.shape[1])
            self.index.add(self._whiten(vec))
            print("  Whitened gallery")
        # Distinct card names, so OCR can search the whole database rather than
        # only the retrieval candidates. Top-K matching capped stage 2 at stage-1
        # recall, and cards like Arcana Knight Joker sit past rank 1000 on blurry
        # crops — unreachable no matter how well the name is read.
        self.all_card_names = sorted({m["card_name"] for m in self.meta})

        print("Loading DINOv2 extractor...")
        self.extractor = DINOv2Extractor(device=device, lora_checkpoint=lora_checkpoint)
        print(f"  Device: {self.extractor.device}")

        self.top_k      = top_k
        self.yolo_conf  = yolo_conf
        self.tta_copies = tta_copies   # 0 = disabled (measured best)
        self.rerank_k   = rerank_k     # 0 = disabled
        self._gallery_nn = {}          # gallery idx -> (vec, neighbour set, k-th score)
        # Offline neighbour table from build_rerank_table.py, used only if it was
        # built from exactly this gallery (vectors and label order).
        self._nn_table = None
        self._gallery_t = None
        table_path = f"{index_path}{'.whiten' if whiten else ''}.nn{rerank_k}.npz"
        if rerank_k > 0 and os.path.exists(table_path):
            t = np.load(table_path)
            if str(t["gallery_sha256"]) == gallery_sha256(self.index, self.meta):
                self._nn_table = (t["ids"], t["kth"])
                print(f"  Re-rank table loaded: {table_path}")
            else:
                print(f"  Warning: {table_path} does not match the index; rebuild it")

        # Calibration is a property of the INDEX, because which confidence signal
        # works depends on the embedding that built it. ArcFace compresses the
        # neighbourhood, which makes every margin-based signal unusable while
        # leaving `sim` fine, so signal, threshold and blend weight all move
        # together with the index.
        calib = load_calibration(index_path + (".whiten" if whiten else ""))

        # Stage 2 — read the card name. Silently disabled without Tesseract.
        self.use_title_ocr  = use_title_ocr and title_ocr.available()
        self.title_alpha    = calib["alpha"] if title_alpha is None else title_alpha
        self.ocr_candidates = ocr_candidates
        self.ocr_skip_gap_ratio = ocr_skip_gap_ratio
        # Consecutive recognize() calls are assumed to be frames of one video:
        # a title read is kept per card position until that box goes unseen
        # for ocr_memory_frames calls.
        self.ocr_memory_frames = ocr_memory_frames
        self._ocr_mem, self._frame = [], 0
        # Crops embedded per frame, steered by measured frame time: one fewer
        # after an over-budget frame, one more when well under, so a lone spike
        # costs one crop for one frame.
        self.frame_budget_ms = frame_budget_ms
        self._emb_mem, self._room = [], 4
        if use_title_ocr and not self.use_title_ocr:
            print("  Title OCR unavailable (no Tesseract) — stage 1 only")
        elif self.use_title_ocr:
            print(f"  Title OCR enabled (alpha={self.title_alpha:g}, "
                  f"candidates={ocr_candidates})")

        # Stage 3 — abstain rather than emit a confident wrong label.
        self.gate_enabled    = gate_enabled
        self.gate_conditions = (gate_conditions if gate_conditions is not None
                                else calib["conditions"])
        # Optional second conjunction, OR-ed with the first (e.g. a lower sim floor plus a
        # clear margin): margin is scale-free, so it keeps recall when lighting lowers every sim.
        self.gate_alt = calib.get("alt_conditions")
        desc = " OR ".join("(" + " AND ".join(f"{c['signal']}>={c['threshold']:g}" for c in cs) + ")"
                           for cs in [self.gate_conditions, self.gate_alt or []] if cs)
        print(f"  Gate: {desc}"
              f"  (OCR rescue at ratio >= {title_ocr.OCR_TRUST_RATIO})")

    # ------------------------------------------------------------------

    def _whiten(self, x):
        y = ((x - self.whiten_mean) @ self.whiten_W).astype(np.float32)
        return y / (np.linalg.norm(y, axis=-1, keepdims=True) + 1e-12)

    def _tta_embed(self, crop_bgr):
        """
        Test-Time Augmentation: embed the crop plus N augmented variants,
        return the L2-normalised average embedding.
        Augmentations: slight rotation, brightness/contrast jitter.
        """
        embs = [self.extractor.extract_array(crop_bgr)]
        h, w = crop_bgr.shape[:2]

        for _ in range(self.tta_copies):
            aug = crop_bgr.copy()
            angle = random.uniform(-10, 10)
            M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            aug = cv2.warpAffine(aug, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
            pil = Image.fromarray(cv2.cvtColor(aug, cv2.COLOR_BGR2RGB))
            pil = ImageEnhance.Brightness(pil).enhance(random.uniform(0.80, 1.20))
            pil = ImageEnhance.Contrast(pil).enhance(random.uniform(0.85, 1.15))
            aug = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
            embs.append(self.extractor.extract_array(aug))

        avg = np.mean(embs, axis=0)
        norm = np.linalg.norm(avg)
        return (avg / norm).astype(np.float32) if norm > 0 else avg.astype(np.float32)

    def _search(self, query_vec, k):
        """Exhaustive inner-product search; on the extractor's GPU for a flat IP index."""
        if not (isinstance(self.index, faiss.IndexFlatIP) and self.extractor.device != "cpu"):
            return self.index.search(query_vec, k=k)
        import torch
        if self._gallery_t is None:
            self._gallery_t = torch.from_numpy(
                self.index.reconstruct_n(0, self.index.ntotal)).to(self.extractor.device)
        q = torch.from_numpy(query_vec).to(self.extractor.device)
        s, ix = torch.topk(q @ self._gallery_t.T, k, dim=1)
        return s.cpu().numpy(), ix.cpu().numpy()

    def _rerank(self, query_vec, scores, indices):
        """
        k-Reciprocal re-ranking (Zhong et al., CVPR 2017), local variant.

        For each top-rerank_k candidate:
          1. Fetch its stored vector from the FAISS index.
          2. Check if the query would fall within that candidate's top-rerank_k
             neighbors (reciprocal neighbor test).
          3. Compute Jaccard similarity between the query's reciprocal set and
             the candidate's reciprocal set.
          4. Blend original cosine score with Jaccard score (lambda=0.3).

        Non-reciprocal candidates are penalized to rank below reciprocal ones.
        """
        k = self.rerank_k
        n = min(k * 2, len(indices))   # work within a local window

        # --- build query's reciprocal set ---
        q_top_k_set = set(indices[:k])
        reciprocal = set()
        cand_nn_cache = {}   # cache per-candidate neighbor sets

        for cand_idx in indices[:k]:
            # A gallery vector's neighbours do not depend on the query, so they are memoised.
            if cand_idx not in self._gallery_nn:
                vec = self.index.reconstruct(int(cand_idx)).reshape(1, -1)
                if self._nn_table is not None:
                    nn_i, kth = self._nn_table[0][cand_idx], self._nn_table[1][cand_idx]
                else:
                    nn_s, nn_i = self._search(vec, k)
                    nn_i, kth = nn_i[0], nn_s[0][-1]
                self._gallery_nn[cand_idx] = (vec, set(nn_i), float(kth))
            cand_vec, cand_nn_set, kth_score = self._gallery_nn[cand_idx]
            cand_nn_cache[cand_idx] = cand_nn_set

            # q is in candidate's top-k if its cosine sim >= the k-th score
            q_sim = float(np.dot(query_vec[0], cand_vec[0]))
            if q_sim >= kth_score:
                reciprocal.add(cand_idx)

        # --- re-score within the window ---
        new_scores = scores.copy()
        for rank in range(n):
            cand_idx = indices[rank]
            orig = float(scores[rank])

            if cand_idx in reciprocal:
                cand_nn_set = cand_nn_cache.get(cand_idx, set())
                inter = len(reciprocal & cand_nn_set)
                union = len(reciprocal | cand_nn_set)
                jaccard = inter / union if union > 0 else 0.0
            else:
                jaccard = 0.0   # penalise non-reciprocal candidates

            new_scores[rank] = 0.7 * orig + 0.3 * jaccard

        # Re-sort the window by blended score, but restore original cosine scores
        # so the caller's min-score threshold still operates in cosine-similarity space.
        window_order = np.argsort(new_scores[:n])[::-1]
        orig_scores_window = scores[:n].copy()
        scores[:n]  = orig_scores_window[window_order]
        indices[:n] = indices[window_order]
        return scores, indices

    # ------------------------------------------------------------------

    def recognize(self, image, yolo_results=None):
        """
        Run detection + recognition on one image.

        Parameters
        ----------
        image : str (path) or numpy BGR array
        yolo_results : detector output for this image, if already computed
            (e.g. on a capture thread); otherwise the detector runs here

        Returns
        -------
        list of dicts, one per detected card:
          {
            "box"        : [x1, y1, x2, y2]   (pixel coords in original image),
            "yolo_conf"  : float,
            "predictions": [
                {"rank": 0, "card_name": str, "score": float, "path": str},
                ...  (top_k entries)
            ],
          }
        """
        if isinstance(image, str):
            img_bgr = cv2.imread(image)
            if img_bgr is None:
                raise FileNotFoundError(f"Cannot read image: {image}")
        else:
            img_bgr = image
        self._frame += 1
        t_frame = time.perf_counter()
        self._ocr_mem = [m for m in self._ocr_mem
                         if self._frame - m["seen"] <= self.ocr_memory_frames]

        # ---- Stage 1: YOLO detect ----------------------------------------
        if yolo_results is None:
            yolo_results = self.detector(img_bgr, conf=self.yolo_conf, verbose=False)
        detections   = []

        if not yolo_results:
            return []
        res = yolo_results[0]
        if getattr(res, "obb", None) is not None:
            quads      = res.obb.xyxyxyxy.cpu().numpy()
            confs      = res.obb.conf.cpu().numpy()
            classes    = res.obb.cls.cpu().numpy().astype(int)
            boxes_xyxy = np.concatenate([quads.min(axis=1), quads.max(axis=1)], axis=1) \
                if len(quads) else np.zeros((0, 4))
        elif res.boxes is not None:
            boxes_xyxy = res.boxes.xyxy.cpu().numpy()
            confs      = res.boxes.conf.cpu().numpy()
            classes    = res.boxes.cls.cpu().numpy().astype(int)
            quads      = [None] * len(boxes_xyxy)
        else:
            return []

        # A card back has no name to look up: report it face-down without embedding it.
        back = np.array([res.names.get(int(c)) == "card_back" for c in classes], dtype=bool)
        for i in np.flatnonzero(back):
            x1, y1, x2, y2 = map(int, boxes_xyxy[i])
            detections.append({
                "box": [max(0, x1), max(0, y1), min(img_bgr.shape[1], x2), min(img_bgr.shape[0], y2)],
                "quad": None if quads[i] is None else quads[i].tolist(),
                "yolo_conf": float(confs[i]), "predictions": [], "sim": 0.0, "margin": 0.0,
                "conf": {}, "ocr": None, "show": False, "gate": "face-down", "fresh": True,
                "face_down": True,
            })
        boxes_xyxy, confs = boxes_xyxy[~back], confs[~back]
        quads = [q for q, b in zip(quads, back) if not b]

        # ---- Stage 2: per-card recognition --------------------------------
        search_k = max(self.top_k, self.rerank_k * 2 + 10) if self.rerank_k > 0 else self.top_k * 10
        cards = []
        for box_xyxy, quad, yolo_conf in zip(boxes_xyxy, quads, confs):
            x1, y1, x2, y2 = map(int, box_xyxy)
            x1 = max(0, x1);  y1 = max(0, y1)
            x2 = min(img_bgr.shape[1], x2);  y2 = min(img_bgr.shape[0], y2)

            if x2 - x1 < 20 or y2 - y1 < 20:
                continue

            if quad is not None and not _card_shaped(quad):
                continue

            # An oriented box fixes the card's axis but not which end is up, so
            # both upright readings are embedded and the better match is kept.
            if quad is None:
                crops = [img_bgr[y1:y2, x1:x2]]
            else:
                upright = _rectify(img_bgr, quad)
                crops = [upright, cv2.rotate(upright, cv2.ROTATE_180)]
            cards.append((box_xyxy, quad, yolo_conf, (x1, y1, x2, y2), crops))

        # Which cards to embed this frame. With a frame budget, only as many crops
        # as fit are embedded: new cards first, then the stalest; the rest reuse
        # the embedding cached at their position, and a new card that does not
        # fit waits a frame.
        todo, reuse = list(range(len(cards))), {}
        if self.frame_budget_ms:
            prev, matched = list(self._emb_mem), {}
            for ci, card in enumerate(cards):
                m = max(prev, key=lambda e: _iou(e["box"], card[3]), default=None)
                if m is not None and _iou(m["box"], card[3]) > 0.5 and len(m["embs"]) == len(card[4]):
                    matched[ci] = m
                    prev.remove(m)
            room = self._room
            todo, used = [], 0
            for ci in sorted(range(len(cards)),
                             key=lambda ci: (ci in matched, -matched[ci]["age"] if ci in matched else 0)):
                if used + len(cards[ci][4]) <= room or not todo:
                    todo.append(ci)
                    used += len(cards[ci][4])
                elif ci in matched:
                    reuse[ci] = matched[ci]

        # Every crop to embed goes through DINOv2 in one batch.
        embs = None
        all_crops = [c for ci in todo for c in cards[ci][4]]
        if all_crops and self.tta_copies == 0:
            try:
                embs = self.extractor.extract_arrays(all_crops)
            except Exception as e:
                print(f"  Warning: batched embedding failed, embedding per crop: {e}")
        card_embs_of, start = {}, 0
        for ci in todo:
            n = len(cards[ci][4])
            card_embs_of[ci] = None if embs is None else embs[start:start + n]
            start += n
        if self.frame_budget_ms:
            self._emb_mem = (
                [{"box": cards[ci][3], "embs": card_embs_of[ci], "age": 0}
                 for ci in todo if card_embs_of[ci] is not None]
                + [{**m, "box": cards[ci][3], "age": m["age"] + 1} for ci, m in reuse.items()])
            card_embs_of.update({ci: m["embs"] for ci, m in reuse.items()})

        for ci, (box_xyxy, quad, yolo_conf, (x1, y1, x2, y2), crops) in enumerate(cards):
            if ci not in card_embs_of:
                continue   # new card over the frame budget: embedded next frame
            card_embs = card_embs_of[ci]
            best = None
            try:
                for j, crop in enumerate(crops):
                    emb = (card_embs[j] if card_embs is not None
                           else self._tta_embed(crop) if self.tta_copies > 0
                           else self.extractor.extract_array(crop))
                    query_vec = emb.reshape(1, -1).astype("float32")
                    if self.whiten_W is not None:
                        query_vec = self._whiten(query_vec)
                    s, ix = self._search(query_vec, search_k)
                    if best is None or s[0][0] > best[0][0][0]:
                        best = (s, ix, crop, query_vec)
            except Exception as e:
                print(f"  Warning: embedding failed for box {box_xyxy}: {e}")
                continue
            scores_raw, indices_raw, card_crop_bgr, query_vec = best
            scores  = scores_raw[0].copy()
            indices = indices_raw[0].copy()

            # k-Reciprocal re-ranking
            if self.rerank_k > 0:
                scores, indices = self._rerank(query_vec, scores, indices)

            # Collapse index rows to distinct cards, keeping each card's best
            # score. The index holds several augmented rows per card, so without
            # this the top-k can be the same card repeated.
            rank_list, seen = [], set()
            for j, i in enumerate(indices):
                name = self.meta[i]["card_name"]
                key = _card_key(name)
                if key in seen:
                    continue
                seen.add(key)
                rank_list.append((name, float(scores[j]), self.meta[i]["abs_path"]))

            # Stage-1 confidence signals, computed over distinct cards.
            conf = _conf_signals([r[1] for r in rank_list]) if rank_list else {}
            sim = conf.get("sim", 0.0)
            margin = conf.get("margin", 0.0)

            # ---- Stage 2: read the card name and re-rank ------------------
            # OCR costs ~1s per detection, so it only runs where it can actually
            # change the answer: when retrieval is not already decisive.  That
            # loses nothing, because every case OCR has been measured to fix was
            # an ambiguous one — the eval_real card it rescued had margin 0.0103,
            # and family confusions (Kuriboh/Magikuriboh) are near-ties by
            # definition.  gap_ratio is used rather than raw margin because it is
            # scale-free and so survives an embedding change.
            stage1_decisive = (
                rank_list
                and all(conf.get(c["signal"], 0.0) >= c["threshold"]
                        for c in self.gate_conditions)
                and conf.get("gap_ratio", 0.0) >= self.ocr_skip_gap_ratio
            )
            mem = None
            if self.ocr_memory_frames:
                box = (x1, y1, x2, y2)
                mem = max(self._ocr_mem, key=lambda m: _iou(m["box"], box), default=None)
                if mem is None or _iou(mem["box"], box) <= 0.5:
                    mem = {"decodes": []}
                    self._ocr_mem.append(mem)
                mem["box"], mem["seen"] = box, self._frame
            ocr_info = None
            if self.use_title_ocr and rank_list and not stage1_decisive:
                cands = rank_list[:self.ocr_candidates]
                prior = None
                if mem and mem["decodes"]:
                    keys = {title_ocr.card_name_key(c[0]) for c in cands}
                    if mem["final"] and mem["key"] not in keys:
                        mem["decodes"] = []   # confirmed card left the candidates: likely swapped
                    else:
                        prior = mem
                ocr_info = title_ocr.identify(card_crop_bgr, [c[0] for c in cands],
                                              all_names=self.all_card_names, prior=prior)
                if mem is not None and ocr_info["decodes"]:
                    final = ocr_info["trusted"] or ocr_info["db_trusted"]
                    key = (ocr_info["db_name"] if ocr_info["db_trusted"] else
                           title_ocr.card_name_key(cands[ocr_info["index"]][0])
                           if ocr_info["index"] >= 0 else None)
                    mem.update(decodes=ocr_info["decodes"], sharpness=ocr_info["sharpness"],
                               final=final, key=key)
                if ocr_info["index"] >= 0:
                    _, _, ratios = title_ocr.match_candidates(
                        ocr_info["text"], [c[0] for c in cands])
                    # Blend against similarities normalised WITHIN the candidate
                    # list. Blending raw similarity made alpha embedding-specific:
                    # under ArcFace every candidate sits near 0.99, so the raw
                    # term went nearly constant, the OCR term dominated, and
                    # accuracy DROPPED 75.0% -> 71.2%. Normalised, alpha=0.6
                    # helps both embeddings (69.2% and 76.9%).
                    cs = np.array([c[1] for c in cands], dtype=float)
                    lo, hi = cs[-1], cs[0]
                    snorm = (cs - lo) / max(1e-9, hi - lo)
                    a = self.title_alpha
                    blended = sorted(range(len(cands)),
                                     key=lambda t: -(a * snorm[t]
                                                     + (1 - a) * ratios[t]))
                    rank_list = [cands[t] for t in blended] + rank_list[len(cands):]

            # ---- Stage 3: gate -------------------------------------------
            # Show when stage 1 is decisive, OR when OCR read the name well
            # enough to be trusted. The OCR arm rescues cards the stage-1 gate
            # would otherwise discard (measured: abstention 38.5% -> 32.7% with
            # no loss of precision).
            stage1_ok = any(all(conf.get(c["signal"], 0.0) >= c["threshold"] for c in cs)
                            for cs in [self.gate_conditions, self.gate_alt] if cs)
            ocr_ok = bool(ocr_info and ocr_info["trusted"])

            # A decisive whole-database name match identifies the card outright,
            # even when retrieval never surfaced it as a candidate. Promote it to
            # the front so the displayed answer matches what was read.
            if ocr_info and ocr_info.get("db_trusted") and ocr_info.get("db_name"):
                # db_name is a title_ocr.card_name_key (uppercase, no separators),
                # so it must be compared with the same normalisation, not the
                # lowercase-hyphen _card_key used for retrieval de-duplication.
                want = ocr_info["db_name"]
                hit = next((i for i, r in enumerate(rank_list)
                            if title_ocr.card_name_key(r[0]) == want), None)
                if hit is not None and hit != 0:
                    rank_list.insert(0, rank_list.pop(hit))
                elif hit is None:
                    for j, mrow in enumerate(self.meta):
                        if title_ocr.card_name_key(mrow["card_name"]) == want:
                            rank_list.insert(0, (mrow["card_name"], float(sim),
                                                 mrow["abs_path"]))
                            break
            if not self.gate_enabled:
                show, gate = True, "gate-disabled"
            elif stage1_ok:
                show, gate = True, "stage1"
            elif ocr_ok or (ocr_info and ocr_info.get("db_trusted")):
                show, gate = True, "ocr-rescue"
            else:
                show, gate = False, "abstain"

            predictions = [
                {
                    "rank":      rank,
                    "card_name": name,
                    "score":     float(score),
                    "path":      path,
                }
                for rank, (name, score, path) in enumerate(rank_list[:self.top_k])
            ]

            detections.append({
                "box":        [x1, y1, x2, y2],
                "quad":       None if quad is None else quad.tolist(),
                "yolo_conf":  float(yolo_conf),
                "predictions": predictions,
                "sim":         float(sim),
                "margin":      float(margin),
                "conf":        {k: float(v) for k, v in conf.items()},
                "ocr":         ocr_info,
                "show":        show,
                "gate":        gate,
                "fresh":       ci not in reuse,   # False: embedding reused under the frame budget
            })

        if self.frame_budget_ms and cards:
            frame_ms = 1000 * (time.perf_counter() - t_frame)
            if frame_ms > self.frame_budget_ms:
                self._room = max(1, self._room - 1)
            elif frame_ms < 0.85 * self.frame_budget_ms and len(all_crops) >= self._room:
                self._room += 1
        return detections

    # ------------------------------------------------------------------

    def annotate(self, image, detections, show_score=True, show_gated=True,
                 hint_min_yolo_conf=0.60):
        """
        Draw bounding boxes + top-1 card name onto a copy of the image.

        Gated-out detections get an amber box and a "hold steady" hint instead of
        a card name — the card was found but is not identifiable, and saying so is
        better than naming the wrong card.  Pass show_gated=False to hide them.

        Parameters
        ----------
        image       : str (path) or BGR numpy array
        detections  : output of recognize()
        show_gated  : draw abstained detections as a hint box

        Returns
        -------
        Annotated BGR numpy array.
        """
        if isinstance(image, str):
            img = cv2.imread(image)
        else:
            img = image.copy()

        GREEN, AMBER = (0, 255, 80), (0, 170, 255)

        for det in detections:
            x1, y1, x2, y2 = det["box"]

            if det.get("face_down"):
                if det["yolo_conf"] >= hint_min_yolo_conf:
                    cv2.rectangle(img, (x1, y1), (x2, y2), (160, 160, 160), 2)
                    believed = det.get("believed")
                    # Drawn in the same grey as an unknown back, and prefixed, because nothing
                    # in this frame supports the name -- it is carried from before the card was
                    # turned. It must not read like the green text of a card actually seen.
                    text = (f"? {believed['card_name'].replace('-', ' ')}" if believed
                            else "face-down")
                    cv2.putText(img, text, (x1 + 2, y1 - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1, cv2.LINE_AA)
                continue

            # Abstained: card detected but not identifiable
            if not det.get("show", True):
                # A weak box is more likely not a card at all, and drawing
                # "hold steady" over every one of those is just clutter.
                # Display heuristic, not a measured threshold.
                if not show_gated or det["yolo_conf"] < hint_min_yolo_conf:
                    continue
                cv2.rectangle(img, (x1, y1), (x2, y2), AMBER, 2)
                hint = "hold steady / move closer"
                (tw, th), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 4, y1), AMBER, -1)
                cv2.putText(img, hint, (x1 + 2, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
                continue

            top1 = det["predictions"][0] if det["predictions"] else None
            cv2.rectangle(img, (x1, y1), (x2, y2), GREEN, 2)

            if top1:
                label = top1["card_name"].replace("-", " ")
                if show_score:
                    label += f"  {top1['score']:.3f}"
                if det.get("gate") == "ocr-rescue":
                    label += "  [ocr]"
                # Background for text
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
                cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 4, y1), GREEN, -1)
                cv2.putText(img, label, (x1 + 2, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

        return img


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Yu-Gi-Oh card recognizer")
    ap.add_argument("image",              help="Input image path")
    ap.add_argument("--yolo",             default=YOLO_WEIGHTS, help="YOLO weights path")
    ap.add_argument("--index",            default=INDEX_PATH,   help="FAISS index path")
    ap.add_argument("--meta",             default=META_PATH,    help="Metadata JSON path")
    ap.add_argument("--top-k",     type=int,   default=TOP_K,   help="Predictions per card")
    ap.add_argument("--tta-copies",  type=int, default=0,
                    help="Augmented copies to average per embedding (0=off, the measured best)")
    ap.add_argument("--rerank-k",    type=int, default=10,
                    help="k for reciprocal re-ranking (0=off, default 10)")
    ap.add_argument("--save",             default=None,         help="Save annotated image here")
    ap.add_argument("--lora-checkpoint",  default=LORA_CKPT,
                    help="LoRA checkpoint matching --index. Pass '' for the frozen "
                         "base model, and then also point --index/--meta at the "
                         "base index, or query and index spaces will not match.")
    args = ap.parse_args()

    recognizer = CardRecognizer(
        yolo_path       = args.yolo,
        index_path      = args.index,
        meta_path       = args.meta,
        lora_checkpoint = args.lora_checkpoint or None,
        top_k           = args.top_k,
        tta_copies      = args.tta_copies,
        rerank_k        = args.rerank_k,
    )

    print(f"\nRecognizing: {args.image}")
    detections = recognizer.recognize(args.image)

    if not detections:
        print("No cards detected.")
        return

    print(f"\nDetected {len(detections)} card(s):\n")
    for i, det in enumerate(detections):
        x1, y1, x2, y2 = det["box"]
        print(f"  Card {i+1}  box=({x1},{y1})→({x2},{y2})  yolo_conf={det['yolo_conf']:.3f}")
        for pred in det["predictions"]:
            print(f"    #{pred['rank']+1}  {pred['card_name']:<45s}  score={pred['score']:.4f}")
        print()

    if args.save:
        annotated = recognizer.annotate(args.image, detections)
        cv2.imwrite(args.save, annotated)
        print(f"Annotated image saved to {args.save}")


if __name__ == "__main__":
    main()
