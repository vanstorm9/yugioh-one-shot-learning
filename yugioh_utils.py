# -*- coding: utf-8 -*-
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import models_lpf.resnet as mod_res

DIM = (244, 244)


def expand_img_dim(img, numOfExp):
    for _ in range(numOfExp):
        img = np.expand_dims(img, axis=0)
    return img


def imgArtCropper(img):
    # Crop includes card name, attribute icon, level stars, full artwork, and
    # type line — all of which survive blur better than artwork alone.
    # Excludes the effect text box and ATK/DEF numbers (low discriminative value).
    if type(img) is np.ndarray:
        height, width = img.shape   # numpy is (rows, cols); PIL's .size below is (w, h)
        img = img[int(0.05*height):int(0.72*height), int(0.05*width):int(0.95*width)]
    else:
        width, height = img.size
        img = img.crop((int(0.05*width), int(0.05*height), int(0.95*width), int(0.72*height)))
    return img


def imgPathToTensor(absPath, dim=DIM):
    img = imgArtCropper(cv2.resize(cv2.imread(absPath, 0), dim, interpolation=cv2.INTER_AREA)) / 255.0
    img = [img] * 3
    img = expand_img_dim(img, 1)
    return torch.from_numpy(img).type('torch.FloatTensor')


def imgPathToNormalizedTensor(absPath, dim=DIM):
    img = imgArtCropper(cv2.resize(cv2.imread(absPath, 0), dim, interpolation=cv2.INTER_AREA))
    # /255 like imgPathToTensor: the gallery embeddings in featureMap*.pkl were built from
    # /255-scaled crops (dictScripts/dictCreate.py), and equalizeHist returns uint8, so
    # without this the query goes in 255x brighter than every row it is compared against.
    img = cv2.equalizeHist(img) / 255.0
    img = [img] * 3
    img = expand_img_dim(img, 1)
    return torch.from_numpy(img).type('torch.FloatTensor')


def imgPathToCVImg(absPath, dim=DIM):
    img = imgArtCropper(cv2.resize(cv2.imread(absPath, 0), dim, interpolation=cv2.INTER_AREA)) / 255.0
    return img


def imgPathToNormalizedCVImg(absPath, dim=DIM):
    img = imgArtCropper(cv2.resize(cv2.imread(absPath, 0), dim, interpolation=cv2.INTER_AREA))
    return cv2.equalizeHist(img)


def imgPathToTranslateCVImg(absPath, translation_matrix, dim=DIM):
    img = cv2.resize(cv2.imread(absPath, 0), dim, interpolation=cv2.INTER_AREA)
    img = cv2.warpAffine(img, translation_matrix, (img.shape[0], img.shape[1]))  # fixed: was img1.shape
    img = imgArtCropper(img) / 255.0
    return img


def imgPathToNormalizedTranslateCVImg(absPath, translation_matrix, dim=DIM):
    img = cv2.resize(cv2.imread(absPath, 0), dim, interpolation=cv2.INTER_AREA)
    img = cv2.warpAffine(img, translation_matrix, (img.shape[0], img.shape[1]))
    img = imgArtCropper(img)
    img = cv2.equalizeHist(img)
    return img


def cvImgToTensor(img):
    if img.ndim < 3:
        img = [img] * 3
        img = expand_img_dim(img, 1)
    elif img.ndim != 3:
        print("Image dimensions neither 1 nor 3 (cvImgToTensor)")
        return None
    return torch.from_numpy(img).type('torch.FloatTensor')


class TripletLoss(nn.Module):
    def __init__(self, margin):
        super(TripletLoss, self).__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative, size_average=True):
        distance_positive = (anchor - positive).pow(2).sum(1)
        distance_negative = (anchor - negative).pow(2).sum(1)
        losses = F.relu(distance_positive - distance_negative + self.margin)
        return losses.mean() if size_average else losses.sum()


class SiameseNetwork(nn.Module):
    """Inference network using ResNet101-LPF backbone."""
    def __init__(self):
        super(SiameseNetwork, self).__init__()
        self.resnet = mod_res.resnet101(filter_size=3)

    def forward_once(self, x):
        return self.resnet(x)

    def forward(self, input1, input2, input3):
        return self.forward_once(input1), self.forward_once(input2), self.forward_once(input3)


def calculateHOGpoints(orb, img1, img2):
    kpts1, descs1 = orb.detectAndCompute(img1, None)
    kpts2, descs2 = orb.detectAndCompute(img2, None)
    if descs2 is None:
        return 0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(descs1, descs2)
    return len(matches)


# ---------------------------------------------------------------------------
# DINOv2 utilities
# ---------------------------------------------------------------------------
# transformers must be imported at module level BEFORE faiss is ever imported
# anywhere in the process — they share conflicting BLAS libraries on macOS.
from transformers import AutoModel as _AutoModel  # noqa: F401  (preload)
import torchvision.transforms as T
from PIL import Image

DINO_DIM = (224, 224)
_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD  = [0.229, 0.224, 0.225]

_dino_transform = T.Compose([
    T.Resize(DINO_DIM),
    T.ToTensor(),
    T.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
])


# DINOv2 sees the WHOLE card, not just the art box.
# Art-cropping was measured to hurt badly (diag_matched_sweep.py): it discards
# the card name, border colour, attribute icon and type line, which are the most
# blur-robust identity cues.  Mean rank of the true card improved ~20x
# (168 -> 8 in a 2k-card index) by dropping the crop.
DINO_USE_ART_CROP = False


def _dino_prep(img_pil):
    if DINO_USE_ART_CROP:
        img_pil = imgArtCropper(img_pil)
    return _dino_transform(img_pil).unsqueeze(0)


def imgPathToRGBTensor(absPath):
    """Load image, return (1,3,224,224) float tensor for DINOv2."""
    return _dino_prep(Image.open(absPath).convert("RGB"))


def imgArrayToRGBTensor(bgr_np):
    """Convert a BGR numpy crop (from cv2/YOLO) to a (1,3,224,224) DINOv2 tensor."""
    return _dino_prep(Image.fromarray(cv2.cvtColor(bgr_np, cv2.COLOR_BGR2RGB)))


class DINOv2Extractor:
    """
    DINOv2-base feature extractor. Returns L2-normalised CLS embeddings.

    Pass lora_checkpoint=<path> to load a fine-tuned LoRA checkpoint produced
    by finetune_arcface.py instead of using the frozen base model.
    """

    def __init__(self, device=None, lora_checkpoint=None, pooling="cls+patch"):
        from transformers import AutoModel
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "mps" \
                if torch.backends.mps.is_available() else "cpu"
        self.device = device
        self.pooling = pooling

        backbone = AutoModel.from_pretrained("facebook/dinov2-base")

        if lora_checkpoint is not None:
            from peft import LoraConfig, get_peft_model
            lora_cfg = LoraConfig(
                r=16, lora_alpha=32,
                target_modules=["query", "value"],
                lora_dropout=0.1, bias="none",
            )
            backbone = get_peft_model(backbone, lora_cfg)
            ckpt = torch.load(lora_checkpoint, map_location=device)
            backbone.load_state_dict(ckpt["backbone"])

        self.model = backbone.eval().to(device)

    def _pool(self, last_hidden_state):
        """
        Pool a (B, 1+P, 768) hidden state to (B, 768), L2-normalised.

        'cls+patch' sums the normalised CLS token and the mean patch token.
        Patch tokens carry localised detail (card name, attribute icon) that
        survives blur better than the global CLS summary alone, and measurably
        beat CLS-only retrieval (see diag_matched_sweep.py).
        """
        cls = last_hidden_state[:, 0, :]
        if self.pooling == "cls":
            v = cls
        elif self.pooling == "patch":
            v = last_hidden_state[:, 1:, :].mean(dim=1)
        else:  # cls+patch
            patch = last_hidden_state[:, 1:, :].mean(dim=1)
            v = F.normalize(cls, p=2, dim=1) + F.normalize(patch, p=2, dim=1)
        return F.normalize(v, p=2, dim=1)

    @torch.no_grad()
    def extract(self, tensor):
        """tensor: (B,3,224,224) float — returns (B, 768) numpy float32, L2-normalised."""
        outputs = self.model(pixel_values=tensor.to(self.device))
        return self._pool(outputs.last_hidden_state).cpu().numpy()

    @torch.no_grad()
    def extract_path(self, absPath):
        """Load one image from disk, return (768,) numpy array."""
        tensor = imgPathToRGBTensor(absPath).to(self.device)
        outputs = self.model(pixel_values=tensor)
        return self._pool(outputs.last_hidden_state).squeeze(0).cpu().numpy()

    @torch.no_grad()
    def extract_arrays(self, bgr_list):
        """Batch of BGR numpy crops -> (N, 768) numpy array, one forward pass."""
        tensor = torch.cat([imgArrayToRGBTensor(c) for c in bgr_list]).to(self.device)
        return self._pool(self.model(pixel_values=tensor).last_hidden_state).cpu().numpy()

    @torch.no_grad()
    def extract_array(self, bgr_np):
        """Extract from a BGR numpy array (e.g. YOLO crop). Returns (768,) numpy array."""
        tensor = imgArrayToRGBTensor(bgr_np).to(self.device)
        outputs = self.model(pixel_values=tensor)
        return self._pool(outputs.last_hidden_state).squeeze(0).cpu().numpy()
