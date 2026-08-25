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
import json
import random
import argparse
import numpy as np
import cv2
from PIL import Image, ImageEnhance

from yugioh_utils import DINOv2Extractor, imgArrayToRGBTensor
import title_ocr
import faiss


def _card_key(card_folder):
    """'Arcana-Knight-Joker-0-6150044' -> 'arcana-knight-joker' (variant-agnostic)"""
    parts = card_folder.split("-")
    while parts and parts[-1].isdigit():
        parts.pop()
    return "-".join(parts).lower()

# ---------------------------------------------------------------------------
# Defaults — override via CLI or CardRecognizer constructor
# ---------------------------------------------------------------------------
YOLO_WEIGHTS = "/opt/homebrew/runs/detect/card_yolov8n_v2/weights/best.pt"
INDEX_PATH   = "./savedModels/dino_index.faiss"
META_PATH    = "./savedModels/dino_meta.json"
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
        lora_checkpoint = None,
        top_k           = TOP_K,
        yolo_conf       = YOLO_CONF,
        tta_copies      = 0,
        rerank_k        = 10,
        use_title_ocr   = True,
        title_alpha     = 0.8,
        ocr_candidates  = 20,
        gate_enabled    = True,
        gate_min_sim    = 0.70,
        gate_min_margin = 0.027,
    ):
        from ultralytics import YOLO

        print("Loading YOLO detector...")
        self.detector = YOLO(yolo_path)

        print("Loading FAISS index...")
        self.index = faiss.read_index(index_path)
        with open(meta_path) as f:
            self.meta = json.load(f)
        print(f"  Index ready: {self.index.ntotal} vectors")

        print("Loading DINOv2 extractor...")
        self.extractor = DINOv2Extractor(device=device, lora_checkpoint=lora_checkpoint)
        print(f"  Device: {self.extractor.device}")

        self.top_k      = top_k
        self.yolo_conf  = yolo_conf
        self.tta_copies = tta_copies   # 0 = disabled (measured best)
        self.rerank_k   = rerank_k     # 0 = disabled

        # Stage 2 — read the card name. Silently disabled without Tesseract.
        self.use_title_ocr  = use_title_ocr and title_ocr.available()
        self.title_alpha    = title_alpha
        self.ocr_candidates = ocr_candidates
        if use_title_ocr and not self.use_title_ocr:
            print("  Title OCR unavailable (no Tesseract) — stage 1 only")
        elif self.use_title_ocr:
            print(f"  Title OCR enabled (alpha={title_alpha}, "
                  f"candidates={ocr_candidates})")

        # Stage 3 — abstain rather than emit a confident wrong label
        self.gate_enabled    = gate_enabled
        self.gate_min_sim    = gate_min_sim
        self.gate_min_margin = gate_min_margin

    # ------------------------------------------------------------------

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
            cand_vec = self.index.reconstruct(int(cand_idx)).reshape(1, -1)
            _, cand_nn = self.index.search(cand_vec, k=k)
            cand_nn_set = set(cand_nn[0])
            cand_nn_cache[cand_idx] = cand_nn_set

            # q is in candidate's top-k if its cosine sim >= the k-th score
            kth_score = float(self.index.search(cand_vec, k=k)[0][0][-1])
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

    def recognize(self, image):
        """
        Run detection + recognition on one image.

        Parameters
        ----------
        image : str (path) or numpy BGR array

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

        # ---- Stage 1: YOLO detect ----------------------------------------
        yolo_results = self.detector(img_bgr, conf=self.yolo_conf, verbose=False)
        detections   = []

        if not yolo_results or yolo_results[0].boxes is None:
            return []

        boxes_xyxy = yolo_results[0].boxes.xyxy.cpu().numpy()
        confs      = yolo_results[0].boxes.conf.cpu().numpy()

        # ---- Stage 2: per-card recognition --------------------------------
        for box_xyxy, yolo_conf in zip(boxes_xyxy, confs):
            x1, y1, x2, y2 = map(int, box_xyxy)
            x1 = max(0, x1);  y1 = max(0, y1)
            x2 = min(img_bgr.shape[1], x2);  y2 = min(img_bgr.shape[0], y2)

            if x2 - x1 < 20 or y2 - y1 < 20:
                continue

            card_crop_bgr = img_bgr[y1:y2, x1:x2]

            # DINOv2 embedding (+ TTA averaging if enabled)
            try:
                if self.tta_copies > 0:
                    emb = self._tta_embed(card_crop_bgr)
                else:
                    emb = self.extractor.extract_array(card_crop_bgr)
            except Exception as e:
                print(f"  Warning: embedding failed for box {box_xyxy}: {e}")
                continue

            # Search top candidates — fetch enough for re-ranking window
            search_k    = max(self.top_k, self.rerank_k * 2 + 10) if self.rerank_k > 0 else self.top_k * 10
            query_vec   = emb.reshape(1, -1).astype("float32")
            scores_raw, indices_raw = self.index.search(query_vec, k=search_k)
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

            # Stage-1 gate signals. `margin` is the decisive one: a low margin
            # means many cards score alike, which is how wrong answers look.
            sim = rank_list[0][1] if rank_list else 0.0
            margin = sim - (rank_list[1][1] if len(rank_list) > 1 else 0.0)

            # ---- Stage 2: read the card name and re-rank ------------------
            ocr_info = None
            if self.use_title_ocr and rank_list:
                cands = rank_list[:self.ocr_candidates]
                ocr_info = title_ocr.identify(card_crop_bgr, [c[0] for c in cands])
                if ocr_info["index"] >= 0:
                    _, _, ratios = title_ocr.match_candidates(
                        ocr_info["text"], [c[0] for c in cands])
                    blended = sorted(
                        range(len(cands)),
                        key=lambda t: -(self.title_alpha * cands[t][1]
                                        + (1 - self.title_alpha) * ratios[t]))
                    rank_list = [cands[t] for t in blended] + rank_list[len(cands):]

            # ---- Stage 3: gate -------------------------------------------
            # Show when stage 1 is decisive, OR when OCR read the name well
            # enough to be trusted. The OCR arm rescues cards the stage-1 gate
            # would otherwise discard (measured: abstention 38.5% -> 32.7% with
            # no loss of precision).
            stage1_ok = sim >= self.gate_min_sim and margin >= self.gate_min_margin
            ocr_ok = bool(ocr_info and ocr_info["trusted"])
            if not self.gate_enabled:
                show, gate = True, "gate-disabled"
            elif stage1_ok:
                show, gate = True, "stage1"
            elif ocr_ok:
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
                "yolo_conf":  float(yolo_conf),
                "predictions": predictions,
                "sim":         float(sim),
                "margin":      float(margin),
                "ocr":         ocr_info,
                "show":        show,
                "gate":        gate,
            })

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
    ap.add_argument("--lora-checkpoint",  default=None,
                    help="LoRA fine-tune checkpoint (savedModels/dino_lora_arcface.pth)")
    args = ap.parse_args()

    recognizer = CardRecognizer(
        yolo_path       = args.yolo,
        index_path      = args.index,
        meta_path       = args.meta,
        lora_checkpoint = args.lora_checkpoint,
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
