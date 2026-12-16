"""
Shared helpers for the quality-gate tests.

The quality gate hypothesis: when a crop is too degraded to identify, the
pipeline should abstain ("hold steady") instead of emitting a confident wrong
label.  For that to work we need a signal, available at inference time and
without knowing the answer, that predicts whether the top-1 prediction is right.

These helpers load the index once, compute candidate gate signals per crop, and
score predictions, so each test file stays about the question it is asking.

faiss must never be imported in a process that later runs torch on MPS (it
segfaults), so index vectors are exported to .npy in a subprocess and searched
with a plain matmul — the index is FlatIP over L2-normalised vectors, so inner
product is cosine similarity.
"""

import os
import subprocess
import sys
import json

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INDEX = os.path.join(REPO, "savedModels", "dino_index.faiss")
META = os.path.join(REPO, "savedModels", "dino_meta.json")


def load_index(index_path=INDEX, meta_path=META, whiten=False):
    """Return (vectors (N,768) memmap, names list, card-base array)."""
    cache = index_path + ".npy"
    if not (os.path.exists(cache)
            and os.path.getmtime(cache) >= os.path.getmtime(index_path)):
        subprocess.run(
            [sys.executable, "-c",
             "import sys, numpy as np, faiss;"
             "idx = faiss.read_index(sys.argv[1]);"
             "np.save(sys.argv[2], idx.reconstruct_n(0, idx.ntotal))",
             index_path, cache], check=True)
    vec = np.load(cache, mmap_mode="r")
    meta = json.load(open(meta_path))
    names = [m["card_name"] for m in meta]
    bases = np.array([base_of(n) for n in names])
    if whiten:
        vec, wh = whiten_gallery(vec)
        return vec, names, bases, wh
    return vec, names, bases


def whiten_gallery(vec):
    """
    PCA-whiten a gallery the way CardRecognizer does, returning (whitened gallery,
    query whitener). The fit must match recognize.py exactly -- same 40k sample under
    seed 0 -- or measured thresholds will not transfer to what production actually runs.
    """
    fit = vec[np.random.default_rng(0).choice(len(vec), min(40000, len(vec)), replace=False)]
    mean = fit.mean(axis=0, dtype=np.float64)
    val, U = np.linalg.eigh(np.cov((fit - mean).T))
    W = (U / np.sqrt(val + 1e-6)).astype(np.float32)

    def wh(x):
        y = ((x - mean) @ W).astype(np.float32)
        return y / (np.linalg.norm(y, axis=-1, keepdims=True) + 1e-12)

    return wh(np.asarray(vec)), wh


def base_of(folder):
    """Arcana-Knight-Joker-0-6150044 -> arcana-knight-joker"""
    p = folder.split("-")
    while p and p[-1].isdigit():
        p.pop()
    return "-".join(p).lower()


# ---------------------------------------------------------------------------
# Candidate gate signals
#
# Each is computable at inference time with no knowledge of the true answer.
# 'lap' and 'ten' measure sharpness, 'area'/'minside' measure how much of the
# frame the card occupies, and the similarity-based ones measure how decisive
# the retrieval was.
# ---------------------------------------------------------------------------
def sharpness_signals(bgr):
    import cv2
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lap = float(cv2.Laplacian(g, cv2.CV_64F).var())
    gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
    ten = float(np.mean(gx ** 2 + gy ** 2))
    h, w = g.shape[:2]
    # Sharpness metrics grow with resolution, so also give a size-normalised one
    return {
        "lap": lap,
        "lap_norm": lap / max(1.0, (h * w) / (300 * 400)),
        "ten": ten,
        "area": float(h * w),
        "minside": float(min(h, w)),
        "brightness": float(g.mean()),
        "contrast": float(g.std()),
    }


def retrieval_signals(sims, bases, k=5):
    """Signals derived from the similarity distribution (no ground truth)."""
    order = np.argpartition(-sims, k * 4)[:k * 4]
    order = order[np.argsort(-sims[order])]
    # Collapse to distinct cards, keeping best score per card
    seen, top = set(), []
    for i in order:
        b = bases[i]
        if b in seen:
            continue
        seen.add(b)
        top.append((b, float(sims[i])))
        if len(top) >= k:
            break
    top1 = top[0][1]
    top2 = top[1][1] if len(top) > 1 else 0.0
    topk = top[-1][1]
    # gap_ratio and softmax_p must match recognize._conf_signals, since the shipped
    # calibration sidecars gate on them; a different normalisation here would measure
    # a threshold that production never applies.
    tail = np.array([s for _, s in top[1:]]) if len(top) > 1 else np.array([0.0])
    sd = max(1e-9, float(tail.std()))
    z = (np.array([s for _, s in top]) - top1) / sd
    p = np.exp(z - z.max())
    p = p / p.sum()
    return {
        "sim": top1,
        "margin": top1 - top2,          # decisiveness of the winner
        "margin_rel": (top1 - top2) / max(1e-6, top1),
        "gap_ratio": (top1 - top2) / max(1e-9, top1 - topk),
        "margin_z": (top1 - top2) / sd,
        "softmax_p": float(p[0]),
    }, top


def evaluate_crop(bgr, gt_base, vec, bases, extractor, k=5, wh=None):
    """Return (signals dict, predicted base, correct bool, top-k list)."""
    emb = extractor.extract_array(bgr)
    if wh is not None:
        emb = wh(emb)
    sims = np.asarray(vec @ emb)
    rsig, top = retrieval_signals(sims, bases, k=k)
    sig = sharpness_signals(bgr)
    sig.update(rsig)
    pred = top[0][0]
    return sig, pred, pred == gt_base, top


def load_eval_crops(sets=("eval_video", "eval_real")):
    """Yield (setname, filename, abs_path, gt_base) for every labelled crop."""
    out = []
    for s in sets:
        mp = os.path.join(REPO, s, "manifest.json")
        if not os.path.exists(mp):
            continue
        for m in json.load(open(mp)):
            # Sets built by label_*.py carry rows that were never reviewed (label null).
            if not m.get("label"):
                continue
            out.append((s, m["file"],
                        os.path.join(REPO, s, "crops", m["file"]),
                        base_of(m["label"] + "-0-0")))
    return out


def get_extractor(lora_checkpoint=None):
    sys.path.insert(0, REPO)
    from yugioh_utils import DINOv2Extractor
    return DINOv2Extractor(lora_checkpoint=lora_checkpoint)


# ---------------------------------------------------------------------------
# Controlled degradations
#
# Shared by test2 (which sweeps one variable at a time) and test4 (which pools every
# level into one labelled set). Degrading a crop that starts out correct is how this
# suite manufactures wrong predictions whose ground truth is still trustworthy: the
# labelled eval sets alone are ~100% correct, so they contain no negatives to fit a
# ROC against, and broadcast crops carry only a per-event label.
# ---------------------------------------------------------------------------
def deg_blur(bgr, s):
    import cv2
    if s <= 0:
        return bgr
    k = int(s * 4) * 2 + 1
    return cv2.GaussianBlur(bgr, (k, k), s)


def deg_downscale(bgr, f):
    import cv2
    if f <= 1.0:
        return bgr
    h, w = bgr.shape[:2]
    small = cv2.resize(bgr, (max(8, int(w / f)), max(8, int(h / f))),
                       interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def deg_jpeg(bgr, q):
    import cv2
    if q >= 100:
        return bgr
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else bgr


def deg_glare(bgr, a):
    import cv2
    if a <= 0:
        return bgr
    h, w = bgr.shape[:2]
    m = np.zeros((h, w), np.float32)
    cv2.ellipse(m, (w // 2, h // 3), (w // 3, h // 4), 20, 0, 360, 1.0, -1)
    m = cv2.GaussianBlur(m, (0, 0), max(h, w) / 12.0) * a
    return np.clip(bgr.astype(np.float32) + m[:, :, None] * 255, 0, 255).astype(np.uint8)


# The tail levels past each original ladder exist because the broadcast fine-tunes are far
# more robust than the frozen backbone these were first written for: r3 got only 8 of 1508
# pooled samples wrong, too few negatives to measure precision against or for a regression
# to show up in. The original levels are unchanged, so earlier per-level rows still compare.
LADDERS = [
    ("blur",      deg_blur,      [0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 26]),
    ("downscale", deg_downscale, [1.0, 1.5, 2, 3, 4, 6, 8, 12, 18, 26, 36]),
    ("jpeg",      deg_jpeg,      [100, 60, 40, 25, 15, 10, 7, 5, 3, 2, 1]),
    ("glare",     deg_glare,     [0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.3, 1.7, 2.2]),
]


def auc(scores, labels):
    """
    Probability that a positive outranks a negative (Mann-Whitney U / ROC AUC).
    0.5 = the signal carries no information; 1.0 = perfect separation.
    Ties count as half, so a constant signal scores exactly 0.5.
    """
    scores = np.asarray(scores, float)
    labels = np.asarray(labels, bool)
    pos, neg = scores[labels], scores[~labels]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty(len(scores), float)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks within tie groups
    uniq, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    sums = np.zeros(len(uniq))
    np.add.at(sums, inv, ranks)
    ranks = (sums / counts)[inv]
    r_pos = ranks[labels].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
