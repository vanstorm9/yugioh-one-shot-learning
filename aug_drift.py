"""
Distribution drift between augmentation renders and real card crops.

The model never sees a raw crop: `finetune_arcface.CardDataset` sends a broadcast render
through `CLEAN_TRANSFORM` (resize to 224) and a real crop through `REAL_TRANSFORM`
(resize 236, crop 224). So 224x224 is the space the two distributions actually meet in, and
every appearance feature here is measured there. Resolution is not lost by that choice — it
re-enters as blur, because a 60 px crop upscaled to 224 is soft — and native card height is
carried as its own feature so the size distribution can be matched directly.

Two layers of measurement:

  style features   25 identity-robust statistics (blur, noise, exposure, colour,
                   compression, glare, illumination, crop framing). Cheap enough to drive a
                   parameter search, and nearly independent of *which* card is in the crop,
                   so a different card mix between the two sets does not fake a gap.

  embedding        DINOv2 FID / MMD / kNN / classifier AUC. Sensitive to content as well as
                   style, so it is only trustworthy when both sets draw on the same cards;
                   used to validate a tuned config, not inside the search loop.

The headline number is `c2st` — a classifier two-sample test. 0.50 means a model given these
features cannot tell a render from a real crop; 1.00 means it always can. Unlike a distance,
it has an interpretable floor, which is what "the distributions are identical" has to mean.
"""
import numpy as np
import cv2
from scipy import linalg, stats

CANON = 224


# ---------------------------------------------------------------------------
# Canonical resize — identical for both sets, so it cannot bias the comparison
# ---------------------------------------------------------------------------
def canon(bgr, size=CANON):
    h, w = bgr.shape[:2]
    interp = cv2.INTER_AREA if (h > size or w > size) else cv2.INTER_LINEAR
    return cv2.resize(bgr, (size, size), interpolation=interp)


# ---------------------------------------------------------------------------
# Style features
# ---------------------------------------------------------------------------
# Immerkaer's noise estimator: this kernel annihilates planes and most edges, so the
# mean absolute response tracks sensor noise rather than image detail.
_N_KERNEL = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)


def _radial_slope(gray):
    """Slope of the radially averaged log power spectrum. Blur and upscaling steepen it."""
    f = np.fft.fftshift(np.abs(np.fft.fft2(gray - gray.mean())) ** 2)
    c = np.array(f.shape) // 2
    y, x = np.indices(f.shape)
    r = np.sqrt((y - c[0]) ** 2 + (x - c[1]) ** 2).astype(int)
    nb = np.bincount(r.ravel())
    prof = np.bincount(r.ravel(), f.ravel()) / np.maximum(nb, 1)
    lo, hi = 3, min(len(prof), c[0])
    if hi - lo < 8:
        return 0.0
    fr = np.log(np.arange(lo, hi, dtype=np.float64))
    pw = np.log(prof[lo:hi] + 1e-12)
    return float(np.polyfit(fr, pw, 1)[0])


def _blockiness(gray):
    """Excess gradient on the 8 px JPEG grid over the off-grid gradient."""
    d = np.abs(np.diff(gray, axis=1))
    on = d[:, 7::8].mean() if d[:, 7::8].size else 0.0
    off = d.mean()
    return float(on / (off + 1e-6))


def _colourfulness(bgr):
    """Hasler-Suesstrunk colourfulness."""
    b, g, r = bgr[..., 0].astype(np.float32), bgr[..., 1].astype(np.float32), bgr[..., 2].astype(np.float32)
    rg, yb = r - g, 0.5 * (r + g) - b
    return float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))


def _illum_gradient(L):
    """Magnitude of a least-squares linear illumination ramp across the crop, per unit width."""
    h, w = L.shape
    yy, xx = np.mgrid[0:h, 0:w]
    A = np.stack([xx.ravel() / w, yy.ravel() / h, np.ones(h * w)], 1).astype(np.float32)
    coef, *_ = np.linalg.lstsq(A, L.ravel().astype(np.float32), rcond=None)
    return float(np.hypot(coef[0], coef[1]))


FEATURES = [
    "log_h", "aspect",
    "lap_var", "tenengrad", "hf_ratio", "spec_slope",
    "noise_imm", "hf_resid",
    "mean_l", "std_l", "p01_l", "p99_l", "frac_sat", "frac_crush",
    "bg_ratio", "rg_ratio", "sat_mean", "sat_std", "colourful",
    "blockiness", "illum_grad", "local_contrast", "frac_specular",
    "border_lum_diff", "border_edge",
]


def style_features(bgr, native_hw=None):
    """25 identity-robust appearance statistics, measured at 224x224.

    native_hw: (h, w) of the crop before the canonical resize. Defaults to the input's own
    shape, which is what you want for a real crop read straight off disk.
    """
    if native_hw is None:
        native_hw = bgr.shape[:2]
    nh, nw = native_hw
    img = canon(bgr)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    L = lab[..., 0].astype(np.float32)
    V, S = hsv[..., 2].astype(np.float32), hsv[..., 1].astype(np.float32)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)

    # High-frequency share of spectral energy.
    F = np.abs(np.fft.fftshift(np.fft.fft2(gray - gray.mean())))
    c = np.array(F.shape) // 2
    yy, xx = np.indices(F.shape)
    rr = np.sqrt((yy - c[0]) ** 2 + (xx - c[1]) ** 2)
    tot = F.sum() + 1e-9

    # Border ring vs interior: a render that pads the card with background, or a detector box
    # that overshoots, both show up as a luminance step and an edge pile-up in the ring.
    m = int(CANON * 0.10)
    ring = np.ones(gray.shape, bool)
    ring[m:-m, m:-m] = False
    interior = ~ring

    b_mean, g_mean, r_mean = [img[..., i].astype(np.float32).mean() + 1e-3 for i in range(3)]
    tiles = L[:224 // 16 * 16, :224 // 16 * 16].reshape(14, 16, 14, 16)

    return {
        "log_h": float(np.log2(max(nh, 1))),
        "aspect": float(nh / max(nw, 1)),
        "lap_var": float(np.log1p(cv2.Laplacian(gray, cv2.CV_32F).var())),
        "tenengrad": float(np.log1p((gmag ** 2).mean())),
        "hf_ratio": float(F[rr > 0.25 * c[0]].sum() / tot),
        "spec_slope": _radial_slope(gray),
        "noise_imm": float(np.abs(cv2.filter2D(gray, -1, _N_KERNEL)).mean() * 0.1253),
        "hf_resid": float((gray - cv2.GaussianBlur(gray, (5, 5), 0)).std()),
        "mean_l": float(L.mean() / 255),
        "std_l": float(L.std() / 255),
        "p01_l": float(np.percentile(L, 1) / 255),
        "p99_l": float(np.percentile(L, 99) / 255),
        "frac_sat": float((V >= 250).mean()),
        "frac_crush": float((V <= 5).mean()),
        "bg_ratio": float(np.log(b_mean / g_mean)),
        "rg_ratio": float(np.log(r_mean / g_mean)),
        "sat_mean": float(S.mean() / 255),
        "sat_std": float(S.std() / 255),
        "colourful": _colourfulness(img),
        "blockiness": _blockiness(gray),
        "illum_grad": _illum_gradient(L),
        "local_contrast": float(tiles.std(axis=(1, 3)).mean()),
        "frac_specular": float(((V >= 235) & (S <= 60)).mean()),
        "border_lum_diff": float(abs(L[ring].mean() - L[interior].mean())),
        "border_edge": float(gmag[ring].mean() / (gmag.mean() + 1e-6)),
    }


def feature_matrix(imgs, native_hws=None):
    """(N, 25) float32 in FEATURES order."""
    if native_hws is None:
        native_hws = [None] * len(imgs)
    rows = [style_features(im, hw) for im, hw in zip(imgs, native_hws)]
    return np.array([[r[k] for k in FEATURES] for r in rows], np.float32)


# ---------------------------------------------------------------------------
# Two-sample drift
# ---------------------------------------------------------------------------
def _ref_scale(real, syn):
    """Scale each feature by the REAL set's std, so a distance reads in real-sigma units.

    Not the pooled std: pooling puts the synthetic spread in the denominator, so a render
    that is simply too variable shrinks its own measured distance. That is backwards — the
    augmenter's main residual error is over-dispersion, and a pooled scale pays it to stay
    that way. The real set is the reference, so it sets the yardstick.

    Floored against the pooled std as well, so a feature that is near-constant in real
    footage cannot divide the distance up to infinity.
    """
    r = real.std(0)
    pooled = np.concatenate([real, syn], 0).std(0)
    return np.maximum(np.maximum(r, 0.1 * pooled), 1e-6)


def var_ratio(real, syn):
    """Per-feature |log(syn_std / real_std)|: 0 when the two spreads agree.

    W1 only sees where a distribution sits, so a render can centre every feature correctly
    and still be identifiable by having wider tails than any real camera produces. This is
    the term that measures that directly.
    """
    rs = np.maximum(real.std(0), 1e-6)
    ss = np.maximum(syn.std(0), 1e-6)
    return np.abs(np.log(ss / rs))


def c2st(a, b, seed=0, n_splits=5):
    """Classifier two-sample test. Returns (balanced accuracy, roc auc).

    Gradient boosting rather than logistic regression: the interesting mismatches are
    non-linear (a render matching the mean brightness but not its tails still loses here).
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    X = np.concatenate([a, b], 0)
    y = np.r_[np.ones(len(a), int), np.zeros(len(b), int)]
    accs, aucs = [], []
    for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, y):
        clf = HistGradientBoostingClassifier(max_iter=150, max_depth=4,
                                             random_state=seed, early_stopping=False)
        clf.fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        accs.append(balanced_accuracy_score(y[te], p > 0.5))
        aucs.append(roc_auc_score(y[te], p))
    return float(np.mean(accs)), float(np.mean(aucs))


def energy_distance(a, b, scale=None):
    """Multivariate energy distance on scaled features — 0 iff the distributions match."""
    if scale is None:
        scale = _ref_scale(a, b)
    A, B = a / scale, b / scale
    d = lambda X, Y: np.sqrt(np.maximum(
        ((X ** 2).sum(1)[:, None] + (Y ** 2).sum(1)[None] - 2 * X @ Y.T), 0)).mean()
    return float(2 * d(A, B) - d(A, A) - d(B, B))


def per_feature(real, syn, with_auc=False):
    """Per-feature W1 (in pooled sigma) and KS statistic, worst first."""
    scale = _ref_scale(real, syn)
    vr = var_ratio(real, syn)
    aucs = auc_excess(real, syn) if with_auc else None
    out = []
    for i, name in enumerate(FEATURES):
        r, s = real[:, i], syn[:, i]
        out.append({
            "feature": name,
            "w1_sigma": float(stats.wasserstein_distance(r, s) / scale[i]),
            "ks": float(stats.ks_2samp(r, s).statistic),
            "var_ratio": float(vr[i]),
            **({"auc": float(0.5 + aucs[i])} if with_auc else {}),
            "real_mean": float(r.mean()), "syn_mean": float(s.mean()),
            "real_std": float(r.std()), "syn_std": float(s.std()),
        })
    out.sort(key=lambda d: -d["w1_sigma"])
    return out


def drift_report(real, syn, seed=0, with_c2st=True):
    """Full style-feature drift between a real bank and a render set."""
    pf = per_feature(real, syn, with_auc=True)
    pf.sort(key=lambda d: -d["auc"])      # most revealing feature first
    rep = {
        "n_real": int(len(real)), "n_syn": int(len(syn)),
        "mean_w1_sigma": float(np.mean([d["w1_sigma"] for d in pf])),
        "max_w1_sigma": float(max(d["w1_sigma"] for d in pf)),
        "mean_ks": float(np.mean([d["ks"] for d in pf])),
        "max_auc": float(max(d["auc"] for d in pf)),
        "mean_var_ratio": float(np.mean([d["var_ratio"] for d in pf])),
        "max_var_ratio": float(max(d["var_ratio"] for d in pf)),
        "mean_auc": float(np.mean([d["auc"] for d in pf])),
        "energy": energy_distance(real, syn),
        "per_feature": pf,
    }
    if with_c2st:
        rep["c2st"], rep["c2st_auc"] = c2st(real, syn, seed=seed)
    return rep


def auc_excess(real, syn):
    """Per-feature |AUC - 0.5|: how well each feature alone identifies a render.

    This is the quantity a classifier two-sample test actually feeds on, and it is what
    `mean_w1_sigma` hides. Averaged over 25 features, repairing the two or three that
    genuinely give a render away moves the mean by almost nothing — so a search driven by the
    mean spends its budget on features that were already fine. Reported per feature, and the
    worst few are what `objective` pushes on.
    """
    from sklearn.metrics import roc_auc_score
    X = np.concatenate([real, syn], 0)
    y = np.r_[np.ones(len(real), int), np.zeros(len(syn), int)]
    out = np.empty(X.shape[1])
    for i in range(X.shape[1]):
        col = X[:, i]
        if not np.isfinite(col).all() or col.std() == 0:
            out[i] = 0.0
            continue
        out[i] = abs(roc_auc_score(y, col) - 0.5)
    return out


def null_floor(real, seed=0, repeats=3):
    """Drift between two halves of the real bank itself — the floor these metrics can reach.

    Two samples of the same distribution do not score 0: with a few hundred crops a
    classifier still finds a little signal and W1 still sees sampling noise. Measuring that
    floor is what makes "the distributions are identical" checkable, because the target is
    this number and not zero. Reported alongside every gap.
    """
    rng = np.random.default_rng(seed)
    out = []
    for i in range(repeats):
        idx = rng.permutation(len(real))
        h = len(real) // 2
        a, b = real[idx[:h]], real[idx[h:2 * h]]
        acc, auc = c2st(a, b, seed=seed + i)
        ex = auc_excess(a, b)
        out.append((acc, auc, float(np.mean([d["w1_sigma"] for d in per_feature(a, b)])),
                    energy_distance(a, b), 0.5 + ex.max(), 0.5 + ex.mean(),
                    float(np.mean(var_ratio(a, b)))))
    m = np.mean(out, 0)
    return {"c2st": float(m[0]), "c2st_auc": float(m[1]),
            "mean_w1_sigma": float(m[2]), "energy": float(m[3]),
            "max_auc": float(m[4]), "mean_auc": float(m[5]),
            "mean_var_ratio": float(m[6])}


def objective(real, syn, seed=0, top_k=5):
    """Single scalar for the tuner: lower is closer. Returns (objective, mean_w1, c2st).

    Three terms, because each alone is steerable the wrong way:

      mean_w1_sigma   pulls every marginal towards the real one. On its own it treats all 25
                      features alike, so it under-weights the few that actually reveal a
                      render.
      top-k AUC       the mean separability of the k most revealing features. This is the
                      term that moves when `border_edge` or `p01_l` is repaired, and it
                      re-targets itself as the worst offenders change.
      c2st            the only term that sees the joint distribution, so it is what stops a
                      candidate from matching all 25 marginals while leaving their
                      interactions wrong. Re-centred on its 0.5 floor.
      var_ratio       penalises a spread wider (or narrower) than the real one. The other
                      three terms are all satisfiable by a render that is centred correctly
                      but too variable, which is this augmenter's standing failure: it draws
                      every effect independently per crop, where a real camera holds its
                      settings fixed for a whole session.
    """
    pf = per_feature(real, syn)
    w1 = float(np.mean([d["w1_sigma"] for d in pf]))
    top = float(np.sort(auc_excess(real, syn))[-top_k:].mean())
    vr = float(np.mean(var_ratio(real, syn)))
    acc, _ = c2st(real, syn, seed=seed, n_splits=3)
    return w1 + 4.0 * top + 2.0 * max(0.0, acc - 0.5) + 0.8 * vr, w1, acc


# ---------------------------------------------------------------------------
# Embedding-space metrics (validation only — content-sensitive, see module docstring)
# ---------------------------------------------------------------------------
def fid(a, b):
    mu_a, mu_b = a.mean(0), b.mean(0)
    sa, sb = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    diff = mu_a - mu_b
    covmean, _ = linalg.sqrtm(sa @ sb, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(sa + sb - 2 * covmean))


def mmd_rbf(a, b, gamma=None):
    """Unbiased MMD^2 with an RBF kernel at the median-heuristic bandwidth."""
    X = np.concatenate([a, b], 0)
    if gamma is None:
        sub = X[np.random.default_rng(0).choice(len(X), min(500, len(X)), replace=False)]
        d2 = ((sub[:, None] - sub[None]) ** 2).sum(-1)
        med = np.median(d2[d2 > 0])
        gamma = 1.0 / (med + 1e-12)
    k = lambda P, Q: np.exp(-gamma * np.maximum(
        (P ** 2).sum(1)[:, None] + (Q ** 2).sum(1)[None] - 2 * P @ Q.T, 0))
    n, m = len(a), len(b)
    kaa, kbb, kab = k(a, a), k(b, b), k(a, b)
    np.fill_diagonal(kaa, 0)
    np.fill_diagonal(kbb, 0)
    return float(kaa.sum() / (n * (n - 1)) + kbb.sum() / (m * (m - 1)) - 2 * kab.mean())


def knn_two_sample(a, b, k=5):
    """Fraction of a point's k nearest neighbours sharing its set. 0.5 = indistinguishable."""
    X = np.concatenate([a, b], 0)
    y = np.r_[np.ones(len(a), int), np.zeros(len(b), int)]
    d = ((X ** 2).sum(1)[:, None] + (X ** 2).sum(1)[None] - 2 * X @ X.T)
    np.fill_diagonal(d, np.inf)
    nn = np.argsort(d, 1)[:, :k]
    return float((y[nn] == y[:, None]).mean())
