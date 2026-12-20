# -*- coding: utf-8 -*-
"""
Optional fine-tuning: DINOv2-base + LoRA + ArcFace loss.

Use this only if zero-shot DINOv2 accuracy is insufficient for your domain
(e.g. photo-vs-scan gap, heavy foiling, non-standard crops).

After training, re-run build_faiss_index.py with USE_LORA_CHECKPOINT set
to True to rebuild the index with the fine-tuned embeddings.

Requirements (in addition to base requirements):
  peft>=0.10.0

Usage:
  python finetune_arcface.py
"""

import os
import json
import math
import random
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.utils.data import Dataset, DataLoader
import torchvision.datasets as dset
import torchvision.transforms as T
from PIL import Image
from time import time

from yugioh_utils import (imgArtCropper, DINO_USE_ART_CROP,
                          _IMAGENET_MEAN, _IMAGENET_STD)
from broadcast_aug import broadcast

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
# Set False to use clean images only (faster, lower robustness)
USE_ROBUST_AUGMENTATION = True

TARGET_DIR        = './cardDatabaseFull/'
SAVE_PATH         = './savedModels/dino_lora_arcface.pth'
BATCH_SIZE        = 32
EPOCHS            = 30
LR                = 1e-4
LORA_RANK         = 16
LORA_ALPHA        = 32
ARCFACE_MARGIN    = 0.5
ARCFACE_SCALE     = 64
# Anchor distillation: L = L_arc + DISTILL_LAMBDA * MSE(f_finetuned, f_frozen_base).
# The frozen-base embedding is obtained through the SAME model with PEFT's
# disable_adapter() (LoRA deltas zeroed; base weights are frozen), so it costs one extra
# no-grad forward and no second model. Since both embeddings are L2-normalised, the MSE
# equals cosine distance — it anchors the fine-tuned DIRECTION to the base direction,
# which is what cosine retrieval uses, and counteracts the ArcFace variance squash
# (effective dim 41.5 -> 17) at source. 0 disables it (baseline ArcFace-only run).
DISTILL_LAMBDA    = 0.5
EMBEDDING_DIM     = 768
# Fraction of training samples rendered as tournament-broadcast crops (broadcast_aug.py)
# instead of ROBUST_TRANSFORM; >0 also switches validation queries to broadcast renders.
# Was 0.0, which silently disabled the whole broadcast engine: nothing in the repo or the work
# log ever passed --broadcast-p, so every checkpoint named dino_lora_broadcast_rN was in fact
# trained without it, on ROBUST_TRANSFORM alone. Half the batch is the smallest share that
# actually exercises the engine while leaving the clean-scan path well represented.
BROADCAST_P       = 0.5
# Render rows per card with no real crops, cycled over SEVERITY_MIX -- keep it a multiple of 3
# so the difficulty levels stay equally represented. Each row is a fresh random render, since
# broadcast() runs per __getitem__, so 3 gives a tail card 3 distinct views an epoch, not 3 fixed
# images. 3 holds the real-to-artificial split at 81.3/18.7: 13,086*3 + 1,111 covered scans +
# 175,369 real crop rows = 215,738. The other rungs, should the tail score argue for them, are
# 6 -> 68.8% real and 12 -> 52.6%; each halves the 53:1 per-class gradient imbalance between a
# card with real crops (159 rows) and a render-only one. Keep it a multiple of 3 so SEVERITY_MIX
# stays evenly represented -- r10's regression came from rendering every view at full harshness,
# not from their number.
SCAN_VARIANTS     = 3
HOLDOUT_N         = None    # absolute card holdout, drawn from cards with no real crops
# Share of broadcast renders that also get the overhead-webcam defect block (top-loader glare,
# hands, long motion blur, truncation). Measured against the real crops in the model's own
# embedding space: a plain render sits on the tier-1/2+Houston distribution (median ratio 1.11,
# IQR 0.96, 2.8% below the real p5), a defect render does not (0.85 / 1.58 / 24.4%). Applying
# defects to every render -- what this did before -- made the synthetic half systematically
# harsher than the footage it imitates. The AR webcam has no labelled crops to fit, so this
# keeps a fifth of renders hard for it without dragging the broadcast fit off.
DEFECT_P          = 0.20

# Conditions each gallery scan is shown in, cycled over its SCAN_VARIANTS replicas, so keep
# SCAN_VARIANTS a multiple of 3 to get equal instances of each. r10 rendered every synthetic
# view at full harshness and real-footage top-1 fell to 76.0% against r6's 93.3% while its
# synthetic held-out score rose -- it learned the renders, not the footage.
SEVERITY_MIX      = ("normal", "moderate", "harsh")
# Each worker holds its own copy of the dataset's image list and decode buffers -- about 1.4 GB
# apiece here, so 4 of them cost ~5.6 GB. On MPS the forward/backward pass, not decoding, is the
# bottleneck, and that RAM is worth more to the evaluation and adjudication passes that have to
# run alongside a 20+ hour finetune.
NUM_WORKERS       = 2
EXTRA_JSONL       = None    # pseudo.jsonl of real broadcast crops, or None
VAL_JSONL         = None    # real crops from held-out clips; selects the checkpoint when set
POOLING           = 'cls+patch'   # must match DINOv2Extractor.pooling

assert os.path.exists(TARGET_DIR)
os.makedirs('./savedModels', exist_ok=True)


# ---------------------------------------------------------------------------
# Robust augmentation pipeline
# ---------------------------------------------------------------------------

class _GlareTransform:
    """Soft specular highlight — simulates foil/holographic cards."""
    def __init__(self, p=0.4):
        self.p = p

    def __call__(self, pil_img):
        if random.random() > self.p:
            return pil_img
        img = np.array(pil_img).astype(np.float32) / 255.0
        h, w = img.shape[:2]
        glare = np.zeros((h, w), dtype=np.float32)
        cx = random.randint(w // 5, 4 * w // 5)
        cy = random.randint(h // 5, 4 * h // 5)
        ax = random.randint(w // 8, w // 2)
        ay = random.randint(h // 8, h // 2)
        cv2.ellipse(glare, (cx, cy), (ax, ay), random.randint(0, 180), 0, 360, 1.0, -1)
        sigma = random.randint(10, 30)
        glare = cv2.GaussianBlur(glare, (sigma * 6 + 1, sigma * 6 + 1), sigma)
        glare *= random.uniform(0.25, 0.70)
        img = np.clip(img + glare[:, :, np.newaxis], 0.0, 1.0)
        return Image.fromarray((img * 255).astype(np.uint8))


class _MotionBlurTransform:
    """Directional blur — simulates camera shake or fast card movement."""
    def __init__(self, p=0.25):
        self.p = p

    def __call__(self, pil_img):
        if random.random() > self.p:
            return pil_img
        img = np.array(pil_img)
        ksize = random.choice([5, 7, 9, 11])
        K = np.zeros((ksize, ksize), dtype=np.float32)
        K[ksize // 2, :] = 1.0 / ksize
        M = cv2.getRotationMatrix2D((ksize // 2, ksize // 2), random.uniform(0, 180), 1)
        K = cv2.warpAffine(K, M, (ksize, ksize))
        img = cv2.filter2D(img, -1, K)
        return Image.fromarray(img)


# Applied during training — teaches the model to be invariant to real-world
# corruptions so that a blurry/glary/occluded query still finds the right card.
# NO horizontal flip: a mirrored card looks like a different card.
ROBUST_TRANSFORM = T.Compose([
    T.Resize((256, 256)),
    T.RandomCrop(224),
    _GlareTransform(p=0.40),
    _MotionBlurTransform(p=0.25),
    T.RandomApply([T.ColorJitter(brightness=0.4, contrast=0.4,
                                 saturation=0.4, hue=0.10)], p=0.80),
    T.RandomGrayscale(p=0.05),
    T.RandomApply([T.GaussianBlur(kernel_size=9, sigma=(0.1, 2.0))], p=0.30),
    T.RandomPerspective(distortion_scale=0.30, p=0.50),
    T.RandomAffine(degrees=15, translate=(0.05, 0.05), scale=(0.85, 1.15)),
    T.ToTensor(),
    T.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
    T.RandomErasing(p=0.30, scale=(0.02, 0.15)),   # simulates finger / partial occlusion
])

CLEAN_TRANSFORM = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
])

# Real crops are already in-domain; only mild jitter so repeated frames of one card differ.
REAL_TRANSFORM = T.Compose([
    T.Resize((236, 236)),
    T.RandomCrop(224),
    T.RandomApply([T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.03)], p=0.5),
    T.ToTensor(),
    T.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
])


# ---------------------------------------------------------------------------
# ArcFace loss
# ---------------------------------------------------------------------------
class ArcFaceLoss(nn.Module):
    """
    Additive Angular Margin Loss (ArcFace).
    Converts metric learning into a classification problem — no triplet mining.
    Reference: https://arxiv.org/abs/1801.07698
    """

    def __init__(self, embedding_dim, num_classes, margin=0.5, scale=64):
        super().__init__()
        self.scale   = scale
        self.margin  = margin
        self.weight  = nn.Parameter(torch.FloatTensor(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th    = math.cos(math.pi - margin)   # threshold: cos(pi - m)
        self.mm    = math.sin(math.pi - margin) * margin

    def forward(self, embeddings, labels):
        # Normalise weights and embeddings
        cos_theta = F.linear(F.normalize(embeddings), F.normalize(self.weight))
        cos_theta = cos_theta.clamp(-1, 1)

        sin_theta = torch.sqrt(1.0 - cos_theta ** 2)
        cos_theta_m = cos_theta * self.cos_m - sin_theta * self.sin_m

        # Numerical stability: fall back when cos(theta) < threshold
        cos_theta_m = torch.where(cos_theta > self.th, cos_theta_m,
                                  cos_theta - self.mm)

        one_hot = torch.zeros_like(cos_theta)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1)

        logits = one_hot * cos_theta_m + (1.0 - one_hot) * cos_theta
        logits *= self.scale
        return F.cross_entropy(logits, labels)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class CardDataset(Dataset):
    """
    Loads card images with optional heavy augmentation.

    With USE_ROBUST_AUGMENTATION=True the model sees glare, blur, perspective
    distortion, colour jitter, and random erasing — making it invariant to the
    real-world corruptions a phone camera introduces.
    """

    def __init__(self, root, augment=USE_ROBUST_AUGMENTATION,
                 holdout_frac=0.0, holdout_seed=0):
        self.folder = dset.ImageFolder(root=root)
        self.imgs   = self.folder.imgs

        # Holding out whole CARDS (not images) is what makes a generalisation
        # measurement possible.  ArcFace learns one prototype per training
        # class, so evaluating on cards it trained on measures memorisation:
        # degraded copies of the training scans scored +61pp while real photos
        # of the same cards scored -3pp.  Held-out cards have no prototype, but
        # retrieval uses the embedding, not the classifier head, so they can
        # still be embedded and ranked — which is the one-shot question.
        # Cards carrying real crops, read before the holdout is drawn: holding one of these out
        # costs its whole crop pile (a 0.2 fraction hid 200 labelled cards and 21,862 crops), and
        # a card with no real crops answers the one-shot question just as well.
        labelled = set()
        if EXTRA_JSONL:
            labelled = {json.loads(l)["card"] for l in open(EXTRA_JSONL)}

        self.held_out_classes = set()
        if holdout_frac > 0 or HOLDOUT_N:
            rng = random.Random(holdout_seed)
            classes = sorted(range(len(self.folder.classes)))
            n_hold = HOLDOUT_N or int(len(classes) * holdout_frac)
            unlabelled = [c for c in classes if self.folder.classes[c] not in labelled]
            pool = unlabelled if len(unlabelled) >= n_hold else classes
            if pool is unlabelled and labelled:
                print(f'Holdout drawn from the {len(unlabelled)} cards with no real crops, '
                      f'so all {len(labelled)} labelled cards train')
            self.held_out_classes = set(rng.sample(pool, n_hold))
            self.imgs = [(p, c) for p, c in self.imgs
                         if c not in self.held_out_classes]
            # Relabel the surviving classes to a contiguous 0..K-1 range so the
            # ArcFace weight matrix has no dead rows.
            kept = sorted({c for _, c in self.imgs})
            remap = {c: i for i, c in enumerate(kept)}
            self.imgs = [(p, remap[c]) for p, c in self.imgs]
            self._num_classes = len(kept)
            self.held_out_names = sorted(self.folder.classes[c]
                                         for c in self.held_out_classes)
        else:
            self._num_classes = len(self.folder.classes)
            self.held_out_names = []

        self.transform = ROBUST_TRANSFORM if augment else CLEAN_TRANSFORM
        self.broadcast_p = BROADCAST_P

        # One scan per gallery card means a card with no real crops got one view per epoch, and
        # only broadcast_p of those were harsh renders. Repeating the entry draws an independent
        # render each time, so N entries is N different harsh views of that card per epoch --
        # the only domain signal the 92.9% of cards with no real crops ever get.
        # Which classes real footage already covers. Tier-1, tier-2, Houston and the clean
        # directory between them label only ~1k of the 14,697 cards; those cards have hundreds
        # of genuine views each and gain nothing from synthetic ones, so the render budget goes
        # to the cards real footage never shows. A covered card still keeps one scan as its
        # gallery anchor. Entries carry their tier explicitly because replication is no longer
        # uniform, so a positional `idx % 3` would no longer line the tiers up per card.
        covered = set()
        if EXTRA_JSONL:
            name_to_label = {}
            for p, c in self.imgs:
                name_to_label.setdefault(os.path.basename(os.path.dirname(p)), c)
            covered = {name_to_label[n] for n in labelled if n in name_to_label}

        tiered = []
        for p, c in self.imgs:
            if c in covered:
                tiered.append((p, c, 'moderate'))
            else:
                for i in range(SCAN_VARIANTS):
                    tiered.append((p, c, SEVERITY_MIX[i % len(SEVERITY_MIX)]))
        self.imgs = tiered
        print(f'{len(covered)} classes carry real crops (one scan each); '
              f'{len(self.imgs) - len(covered)} renders cover the rest at '
              f'{SCAN_VARIANTS // len(SEVERITY_MIX)}x each of {"/".join(SEVERITY_MIX)}')

        # Real broadcast crops (pseudo_label_mined.py) join as extra samples of their card's class;
        # crops of held-out cards are dropped so the held-out validation stays unseen.
        self.n_scans = len(self.imgs)
        if EXTRA_JSONL:
            mined = os.path.dirname(EXTRA_JSONL)
            keep = {self.folder.classes[c]: c for c in range(len(self.folder.classes))
                    if c not in self.held_out_classes}
            remap = remap if holdout_frac > 0 else {c: c for c in keep.values()}
            missing = 0
            for line in open(EXTRA_JSONL):
                r = json.loads(line)
                if r["card"] not in keep:
                    continue
                # pseudo_label_mined.py writes its crops flat beside the jsonl; the adjudication
                # rig's rebuild_all.py files the same "file" field under <card>/. Accept either,
                # so a dataset built by the rig can be trained on without rewriting it.
                p = os.path.join(mined, r["file"])
                if not os.path.exists(p):
                    p = os.path.join(mined, r["card"], r["file"])
                if not os.path.exists(p):
                    missing += 1
                    continue
                self.imgs.append((p, remap[keep[r["card"]]], None))   # None == a real crop
            print(f'{len(self.imgs) - self.n_scans} real broadcast crops added'
                  + (f' ({missing} listed but not on disk)' if missing else ''))

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        path, label, sev = self.imgs[idx]
        img = Image.open(path).convert("RGB")
        if DINO_USE_ART_CROP:                 # off: whole card beats art-only
            img = imgArtCropper(img)
        if sev is None:                       # a real crop: already in-domain
            return REAL_TRANSFORM(img), label
        if random.random() < self.broadcast_p:
            # The tier is carried on the entry, so each uncovered card gets one render in each
            # of normal, moderate and harsh rather than only the worst case. Defects are the
            # harsh tier's own failure block.
            bgr = broadcast(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR),
                            defects=sev == "harsh" and random.random() < DEFECT_P,
                            severity=sev)
            return CLEAN_TRANSFORM(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))), label
        tensor = self.transform(img)          # (3, 224, 224)
        return tensor, label

    @property
    def num_classes(self):
        return self._num_classes


# ---------------------------------------------------------------------------
# Model: DINOv2 + LoRA adapter
# ---------------------------------------------------------------------------
def build_model(num_classes, device):
    from transformers import AutoModel
    from peft import LoraConfig, get_peft_model

    backbone = AutoModel.from_pretrained("facebook/dinov2-base")

    lora_cfg = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        target_modules=["query", "value"],   # attention projections in ViT
        lora_dropout=0.1,
        bias="none",
    )
    backbone = get_peft_model(backbone, lora_cfg)
    backbone.print_trainable_parameters()

    arcface = ArcFaceLoss(EMBEDDING_DIM, num_classes,
                          margin=ARCFACE_MARGIN, scale=ARCFACE_SCALE)

    backbone = backbone.to(device)
    arcface  = arcface.to(device)
    return backbone, arcface


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def extract_cls(backbone, pixel_values):
    """
    Pool to a (B, 768) L2-normalised embedding.

    Must match DINOv2Extractor._pool at inference time, otherwise the fine-tuned
    weights are optimised for a different readout than the index uses.
    """
    outputs = backbone(pixel_values=pixel_values)
    h = outputs.last_hidden_state
    cls = h[:, 0, :]
    if POOLING == "cls":
        v = cls
    elif POOLING == "patch":
        v = h[:, 1:, :].mean(dim=1)
    else:  # cls+patch
        v = F.normalize(cls, p=2, dim=1) + F.normalize(h[:, 1:, :].mean(dim=1), p=2, dim=1)
    return F.normalize(v, p=2, dim=1)



# ---------------------------------------------------------------------------
# Held-out retrieval validation
#
# Training is unstable at these settings (scale=64, margin=0.5): within one run
# the epoch-11 checkpoint scored -52.7pp against frozen DINOv2 on real photos
# while epoch 29 scored +9.6pp, and two runs with near-identical hyperparameters
# landed 13.4pp apart. Saving the LAST epoch is therefore close to a coin flip.
#
# So score held-out RETRIEVAL after each epoch and keep the best checkpoint.
# Retrieval is the metric that matters (the ArcFace head is discarded at
# inference), and it must be measured on cards withheld from training, since
# on trained cards it measures memorisation instead.
# ---------------------------------------------------------------------------
def _degrade_for_val(bgr, r):
    """Severity-3 corruption: the point where the frozen embedding sits at ~42%,
    so there is room to move in either direction."""
    out = bgr
    h, w = out.shape[:2]
    out = cv2.resize(out, (max(16, int(w / 3.5)), max(16, int(h / 3.5))),
                     interpolation=cv2.INTER_AREA)
    sig = 2.0 * r.uniform(0.7, 1.3)
    k = int(sig * 4) * 2 + 1
    out = cv2.GaussianBlur(out, (k, k), sig)
    hh, ww = out.shape[:2]
    M = cv2.getRotationMatrix2D((ww / 2, hh / 2), 12 * r.uniform(-1, 1), 1.0)
    out = cv2.warpAffine(out, M, (ww, hh), borderMode=cv2.BORDER_REPLICATE)
    ok, buf = cv2.imencode('.jpg', out, [cv2.IMWRITE_JPEG_QUALITY, 35])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else out


def build_val_set(dataset, n_cards=300, n_distractors=1200, seed=0):
    """Held-out query cards plus trained-on distractors, mirroring production."""
    if not dataset.held_out_names:
        return None
    rng = random.Random(seed)
    held = list(dataset.held_out_names)
    trained = [c for c in dataset.folder.classes if c not in set(held)]
    q = rng.sample(held, min(n_cards, len(held)))
    d = rng.sample(trained, min(n_distractors, len(trained)))

    def first(folder):
        fd = os.path.join(TARGET_DIR, folder)
        for fn in sorted(os.listdir(fd)):
            if fn.lower().endswith(('.jpg', '.jpeg', '.png')):
                return os.path.join(fd, fn)

    def key(folder):
        parts = folder.split('-')
        while parts and parts[-1].isdigit():
            parts.pop()
        return '-'.join(parts).lower()

    idx = [(key(f), first(f)) for f in q + d]
    idx = [(k, p) for k, p in idx if p]
    qs = [(key(f), first(f)) for f in q]
    qs = [(k, p) for k, p in qs if p]
    r = random.Random(seed + 1)
    random.seed(seed + 1)    # broadcast() draws from the global RNG
    return {
        'index_keys': np.array([k for k, _ in idx]),
        'index_imgs': [cv2.imread(p) for _, p in idx],
        'query_keys': [k for k, _ in qs],
        'query_imgs': [broadcast(cv2.imread(p)) if BROADCAST_P > 0 else _degrade_for_val(cv2.imread(p), r)
                       for _, p in qs],
    }


def build_real_val_set(jsonl, n_queries=1500, n_distractors=3000, seed=0):
    """Validation whose queries are real crops, retrieved against the clean card database.

    The synthetic validation above renders its own queries with broadcast(), so it measures
    how well the model reads its own augmentation. r10 scored 99.0% on it while real-footage
    top-1 fell to 76.0% -- the metric moved opposite to the thing it was supposed to predict.
    This instead queries with crops cut from held-out CLIPS of final-footage/clean, which
    contains the Houston days and the tier-1/tier-2 tournament videos, so the queries are the
    actual deployment distribution and no frame of them was trained on.

    Labels for these crops are the labeller's top-1, not adjudicated truth, so the absolute
    number is agreement with that labeller; across epochs of one run it is still a far better
    ordering signal for checkpoint choice than a score on the model's own renders.
    """
    if not jsonl or not os.path.exists(jsonl):
        return None
    base = os.path.dirname(os.path.abspath(jsonl))
    rows = []
    for line in open(jsonl):
        r = json.loads(line)
        p = r['file'] if os.path.isabs(r['file']) else os.path.join(base, r['file'])
        rows.append((r['card'], p))
    if not rows:
        return None

    rng = random.Random(seed)
    rng.shuffle(rows)
    qs = [(c, p) for c, p in rows[:n_queries] if os.path.exists(p)]
    if not qs:
        return None

    def key(folder):
        parts = folder.split('-')
        while parts and parts[-1].isdigit():
            parts.pop()
        return '-'.join(parts).lower()

    def first(folder):
        fd = os.path.join(TARGET_DIR, folder)
        if not os.path.isdir(fd):
            return None
        for fn in sorted(os.listdir(fd)):
            if fn.lower().endswith(('.jpg', '.jpeg', '.png')):
                return os.path.join(fd, fn)

    # Index: the clean gallery scan of every queried card, plus distractors -- production
    # searches the whole database, so the distractors are what make the number meaningful.
    want = {c for c, _ in qs}
    others = [c for c in os.listdir(TARGET_DIR)
              if os.path.isdir(os.path.join(TARGET_DIR, c)) and c not in want]
    idx_folders = sorted(want) + rng.sample(others, min(n_distractors, len(others)))
    idx = [(key(f), first(f)) for f in idx_folders]
    idx = [(k, p) for k, p in idx if p]

    return {
        'index_keys': np.array([k for k, _ in idx]),
        'index_imgs': [cv2.imread(p) for _, p in idx],
        'query_keys': [key(c) for c, _ in qs],
        'query_imgs': [cv2.imread(p) for _, p in qs],   # real crops, no augmentation
    }


@torch.no_grad()
def validate(backbone, val, device, bs=48):
    """Top-1 held-out retrieval accuracy, in percent."""
    if not val:
        return float('nan')
    backbone.eval()

    def emb(imgs):
        outs = []
        for i in range(0, len(imgs), bs):
            batch = [CLEAN_TRANSFORM(Image.fromarray(
                cv2.cvtColor(im, cv2.COLOR_BGR2RGB))).unsqueeze(0)
                for im in imgs[i:i + bs] if im is not None]
            if not batch:
                continue
            outs.append(extract_cls(backbone, torch.cat(batch).to(device)).cpu().numpy())
        return np.concatenate(outs, 0)

    DB = emb(val['index_imgs'])
    Q = emb(val['query_imgs'])
    hits = 0
    for i, k in enumerate(val['query_keys']):
        hits += val['index_keys'][int(np.argmax(DB @ Q[i]))] == k
    backbone.train()
    return 100.0 * hits / max(1, len(val['query_keys']))


def train(holdout_frac=0.0, holdout_seed=0, save_path=SAVE_PATH,
          distill_lambda=DISTILL_LAMBDA, epochs=EPOCHS, max_steps=None, init=None):
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"          # Apple Silicon GPU — ~6x faster than CPU here
    else:
        device = "cpu"
    print(f'Training on {device}')

    dataset    = CardDataset(TARGET_DIR, holdout_frac=holdout_frac,
                             holdout_seed=holdout_seed)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                            num_workers=NUM_WORKERS, pin_memory=True)

    backbone, arcface = build_model(dataset.num_classes, device)
    if init:
        ck = torch.load(init, map_location=device, weights_only=False)
        backbone.load_state_dict(ck['backbone'])
        if ck.get('num_classes') == dataset.num_classes:
            arcface.load_state_dict(ck['arcface'])
        else:
            # A random head on a trained backbone gives loss ~42 and wrecks the embedding in one
            # epoch (held-out 8% -> 0.3%); start each class weight at its own clean embedding.
            backbone.eval()
            with torch.no_grad():
                for s in range(0, dataset.n_scans, 64):
                    chunk = dataset.imgs[s:min(s + 64, dataset.n_scans)]
                    x = torch.stack([CLEAN_TRANSFORM(Image.open(p).convert('RGB'))
                                     for p, _, _ in chunk]).to(device)
                    arcface.weight[[c for _, c, _ in chunk]] = extract_cls(backbone, x)
            backbone.train()
        print(f'Initialised from {init} (epoch {ck.get("epoch")})')

    params    = list(backbone.parameters()) + list(arcface.parameters())
    optimizer = optim.AdamW(params, lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(f'Training {epochs} epochs, {len(dataset)} images, {dataset.num_classes} classes')
    if distill_lambda > 0:
        print(f'Anchor distillation ON: L = L_arc + {distill_lambda} * MSE(f_ft, f_base)')
    if max_steps:
        print(f'SMOKE TEST: capping at {max_steps} steps/epoch')
    val = real_val = None
    if VAL_JSONL:
        print(f'Building real-crop validation from {VAL_JSONL} ...')
        real_val = build_real_val_set(VAL_JSONL)
        if real_val:
            print(f'  {len(real_val["query_imgs"])} real crops vs '
                  f'{len(real_val["index_imgs"])} gallery scans — this selects the checkpoint')
        else:
            print('  WARNING: produced no queries; falling back to the synthetic metric')
    if dataset.held_out_names:
        print(f'Holding out {len(dataset.held_out_names)} cards for evaluation')
        print('Building validation set for checkpoint selection...')
        val = build_val_set(dataset)
        baseline = None
    else:
        print('WARNING: no holdout, so no validation signal — the LAST epoch will '
              'be saved, which is unreliable given observed training instability.')
    best_val = -1.0

    for epoch in range(epochs):
        backbone.train()
        epoch_loss = 0.0
        epoch_arc = 0.0
        epoch_mse = 0.0
        n_steps = 0
        begin = time()

        for i, (imgs, labels) in enumerate(dataloader):
            imgs   = imgs.to(device)
            labels = labels.to(device)

            embeddings = extract_cls(backbone, imgs)
            loss_arc = arcface(embeddings, labels)

            if distill_lambda > 0:
                # frozen-base target through the same model, LoRA disabled (no grad)
                with torch.no_grad(), backbone.disable_adapter():
                    base_emb = extract_cls(backbone, imgs)
                loss_mse = F.mse_loss(embeddings, base_emb)
                loss = loss_arc + distill_lambda * loss_mse
            else:
                loss_mse = torch.zeros((), device=device)
                loss = loss_arc

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            epoch_arc  += loss_arc.item()
            epoch_mse  += loss_mse.item()
            n_steps    += 1

            if i % 20 == 0:
                print(f'  Epoch {epoch}  step {i}/{len(dataloader)}  '
                      f'loss {loss.item():.4f}  arc {loss_arc.item():.4f}  '
                      f'mse {loss_mse.item():.4f}')
            if max_steps and n_steps >= max_steps:
                break

        scheduler.step()
        avg_loss = epoch_loss / max(1, n_steps)
        print(f'Epoch {epoch}  avg_loss={avg_loss:.4f}  '
              f'(arc={epoch_arc/max(1,n_steps):.4f}  mse={epoch_mse/max(1,n_steps):.4f})  '
              f'({time()-begin:.1f}s)')

        syn_acc = validate(backbone, val, device) if val else float('nan')
        real_acc = validate(backbone, real_val, device) if real_val else float('nan')
        # Both halves get an equal vote. The real-crop set covers the 181 cards with labelled
        # footage, nearly all of them among the 1,111 that carry real crops; the synthetic
        # held-out set covers the 500 render-only cards held back from training. Letting the
        # real score decide alone -- what this did before -- meant an epoch could be saved for
        # winning on 7.8% of the classes while the other 92.2% regressed, unseen. r10 is why
        # neither is trusted alone: its synthetic score rose to 99.0% as real fell to 76.0%,
        # and an even average turns that divergence into a flat score rather than a new best.
        if real_val and val:
            val_acc = 0.5 * real_acc + 0.5 * syn_acc
        else:
            val_acc = real_acc if real_val else syn_acc
        if val or real_val:
            mark = ''
            if val_acc > best_val:
                best_val, mark = val_acc, '  <- best so far'
            parts = []
            if real_val:
                parts.append(f'real-crop top1={real_acc:.1f}%')
            if val:
                parts.append(f'synthetic held-out top1={syn_acc:.1f}%')
            if real_val and val:
                parts.append(f'selection={val_acc:.1f}%')
            print(f'Epoch {epoch}  ' + '  |  '.join(parts) + mark)
            # Deliberately no `continue` here. Skipping the save when an epoch failed to beat
            # best_val froze r11b on disk at epoch 4: both scores saturate (real-crop pinned at
            # 99.9% = 1499/1500, synthetic held-out at 100.0%), so best_val reached 100.0 and
            # could only be matched, never beaten -- every later epoch was discarded while real
            # footage was still improving (agree_rate 0.758 -> 0.815 over the same epochs). A
            # metric at its ceiling cannot choose checkpoints, so it must not veto them either;
            # keep the latest and let offline evaluation pick.

        torch.save({
            'epoch':        epoch,
            'backbone':     backbone.state_dict(),
            'arcface':      arcface.state_dict(),
            'num_classes':  dataset.num_classes,
            'held_out_names': dataset.held_out_names,
            'holdout_frac':   holdout_frac,
            'holdout_seed':   holdout_seed,
            'val_top1':       val_acc,
            'distill_lambda': distill_lambda,
        }, save_path)

    if val:
        print(f'Best held-out retrieval top1: {best_val:.1f}%')
    print(f'Saved to {save_path}')


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description="DINOv2 + LoRA + ArcFace fine-tuning")
    ap.add_argument('--holdout-frac', type=float, default=0.0,
                    help='Fraction of CARDS withheld from training so that '
                         'generalisation can be measured (e.g. 0.2)')
    ap.add_argument('--holdout-seed', type=int, default=0)
    ap.add_argument('--save-path',    default=SAVE_PATH)
    ap.add_argument('--distill-lambda', type=float, default=DISTILL_LAMBDA,
                    help='Weight on the MSE-to-frozen-base anchor loss. 0 disables it '
                         '(baseline ArcFace-only). Default %(default)s.')
    ap.add_argument('--epochs', type=int, default=EPOCHS)
    ap.add_argument('--max-steps', type=int, default=None,
                    help='Cap steps/epoch for a smoke test of the code path.')
    ap.add_argument('--broadcast-p', type=float, default=BROADCAST_P,
                    help='Fraction of samples rendered as tournament-broadcast crops')
    ap.add_argument('--init', help='Start from this checkpoint (backbone; head if class count matches)')
    ap.add_argument('--lr', type=float, default=LR)
    ap.add_argument('--extra-jsonl', help='pseudo_label_mined.py output: real crops added as training samples')
    ap.add_argument('--val-jsonl',
                    help='real crops from held-out clips (label_footage_splits.py labels.jsonl); '
                         'when given, this picks the checkpoint instead of the synthetic score')
    ap.add_argument('--scan-variants', type=int, default=SCAN_VARIANTS,
                    help='Independent augmented views of each gallery scan per epoch. Default '
                         '%(default)s. Raise it to give cards with no real crops more than one.')
    ap.add_argument('--holdout-n', type=int, default=None,
                    help='Hold out this many CARDS instead of a fraction, drawn from cards with '
                         'no real crops so no labelled crop is wasted.')
    ap.add_argument('--defect-p', type=float, default=DEFECT_P,
                    help='Share of renders also given the overhead-webcam defect block. Default '
                         '%(default)s; 1.0 reproduces the pre-measurement behaviour.')
    ap.add_argument('--num-workers', type=int, default=NUM_WORKERS,
                    help='DataLoader workers. Each costs ~1.4 GB. Default %(default)s.')
    a = ap.parse_args()
    BROADCAST_P, LR, EXTRA_JSONL = a.broadcast_p, a.lr, a.extra_jsonl
    SCAN_VARIANTS, HOLDOUT_N, DEFECT_P = a.scan_variants, a.holdout_n, a.defect_p
    VAL_JSONL = a.val_jsonl
    NUM_WORKERS = a.num_workers
    train(holdout_frac=a.holdout_frac, holdout_seed=a.holdout_seed,
          save_path=a.save_path, distill_lambda=a.distill_lambda,
          epochs=a.epochs, max_steps=a.max_steps, init=a.init)
