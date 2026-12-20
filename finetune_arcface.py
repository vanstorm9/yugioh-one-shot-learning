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
import broadcast_aug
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
BROADCAST_P       = 0.0
# Which render profiles the broadcast fraction draws from, comma-separated (aug_profiles/*.json,
# fitted by tune_broadcast_aug.py against real crops of that capture domain). One is picked per
# sample, so a mix teaches every domain at once. None keeps the hand-tuned DEFAULTS.
BROADCAST_PROFILES = None
EXTRA_JSONL       = None    # pseudo.jsonl of real broadcast crops, or None
POOLING           = 'cls+patch'   # must match DINOv2Extractor.pooling

assert os.path.exists(TARGET_DIR)
os.makedirs('./savedModels', exist_ok=True)


# ---------------------------------------------------------------------------
# Robust augmentation pipeline
# ---------------------------------------------------------------------------

def _resolve_profiles(spec):
    """'webcam,duel' -> [(cfg, defects), ...] for broadcast(); None -> the hand-tuned DEFAULTS.

    Returned as a list so __getitem__ can pick one per sample: a model that has to work on
    broadcast footage, the duel capture and the overhead webcam should see all three.
    """
    if not spec:
        return [(None, True)]
    import json as _json
    out = []
    for name in (s.strip() for s in spec.split(",") if s.strip()):
        if name == "default":
            out.append((None, True))
            continue
        path = name if os.path.isfile(name) else \
            os.path.join(broadcast_aug.PROFILE_DIR, f"{name}.json")
        if not os.path.isfile(path):
            raise SystemExit(f"no augmentation profile {path} — run tune_broadcast_aug.py")
        meta = _json.load(open(path))
        out.append(({**broadcast_aug.DEFAULTS, **meta["params"]}, meta.get("defects", True)))
        print(f"aug profile {name}: c2st "
              f"{meta.get('metrics_holdout', {}).get('before', {}).get('c2st', float('nan')):.3f}"
              f" -> {meta.get('metrics_holdout', {}).get('after', {}).get('c2st', float('nan')):.3f}")
    return out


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

        # clamp_min keeps the sqrt off zero: d/dx sqrt(x) at 0 is inf, so an embedding
        # that lands exactly on its class weight (cos == 1) would push inf into the
        # gradient and NaN every subsequent loss.
        sin_theta = torch.sqrt((1.0 - cos_theta ** 2).clamp_min(1e-7))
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
        self.held_out_classes = set()
        if holdout_frac > 0:
            rng = random.Random(holdout_seed)
            classes = sorted(range(len(self.folder.classes)))
            n_hold = int(len(classes) * holdout_frac)
            self.held_out_classes = set(rng.sample(classes, n_hold))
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
        self.profiles = _resolve_profiles(BROADCAST_PROFILES)

        # Real broadcast crops (pseudo_label_mined.py) join as extra samples of their card's class;
        # crops of held-out cards are dropped so the held-out validation stays unseen.
        self.n_scans = len(self.imgs)
        if EXTRA_JSONL:
            mined = os.path.dirname(EXTRA_JSONL)
            keep = {self.folder.classes[c]: c for c in range(len(self.folder.classes))
                    if c not in self.held_out_classes}
            remap = remap if holdout_frac > 0 else {c: c for c in keep.values()}
            for line in open(EXTRA_JSONL):
                r = json.loads(line)
                if r["card"] in keep:
                    self.imgs.append((os.path.join(mined, r["file"]), remap[keep[r["card"]]]))
            print(f'{len(self.imgs) - self.n_scans} real broadcast crops added')

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        path, label = self.imgs[idx]
        img = Image.open(path).convert("RGB")
        if DINO_USE_ART_CROP:                 # off: whole card beats art-only
            img = imgArtCropper(img)
        if idx >= self.n_scans:
            return REAL_TRANSFORM(img), label
        if random.random() < self.broadcast_p:
            cfg, defects = random.choice(self.profiles)
            bgr = broadcast(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR),
                            defects=defects, cfg=cfg)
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

    def read(folders):
        """(key, image) for every folder whose first image actually decodes.

        Filtering here rather than in validate()'s emb() keeps keys and rows aligned:
        dropping an unreadable image there but keeping its key shifts every later row,
        so index_keys[argmax(...)] returns a neighbouring card and the held-out top-1
        that picks the saved checkpoint is wrong.
        """
        out = []
        for f in folders:
            p = first(f)
            im = cv2.imread(p) if p else None
            if im is not None:
                out.append((key(f), im))
        return out

    idx = read(q + d)
    qs = read(q)
    r = random.Random(seed + 1)
    random.seed(seed + 1)    # broadcast() draws from the global RNG
    return {
        'index_keys': np.array([k for k, _ in idx]),
        'index_imgs': [im for _, im in idx],
        'query_keys': [k for k, _ in qs],
        'query_imgs': [broadcast(im) if BROADCAST_P > 0 else _degrade_for_val(im, r)
                       for _, im in qs],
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
                            num_workers=4, pin_memory=True)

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
                    x = torch.stack([CLEAN_TRANSFORM(Image.open(p).convert('RGB')) for p, _ in chunk]).to(device)
                    arcface.weight[[c for _, c in chunk]] = extract_cls(backbone, x)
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
    val = None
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

        val_acc = validate(backbone, val, device) if val else float('nan')
        if val:
            mark = ''
            if val_acc > best_val:
                best_val, mark = val_acc, '  <- best so far'
            print(f'Epoch {epoch}  held-out retrieval top1={val_acc:.1f}%{mark}')
            if val_acc < best_val:
                continue          # keep the better earlier checkpoint on disk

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
    ap.add_argument('--aug-profile', default=BROADCAST_PROFILES,
                    help='comma-separated aug_profiles/*.json fitted to real crops '
                         '(e.g. webcam,duel,tournament). Default: hand-tuned DEFAULTS.')
    a = ap.parse_args()
    BROADCAST_P, LR, EXTRA_JSONL = a.broadcast_p, a.lr, a.extra_jsonl
    BROADCAST_PROFILES = a.aug_profile
    train(holdout_frac=a.holdout_frac, holdout_seed=a.holdout_seed,
          save_path=a.save_path, distill_lambda=a.distill_lambda,
          epochs=a.epochs, max_steps=a.max_steps, init=a.init)
