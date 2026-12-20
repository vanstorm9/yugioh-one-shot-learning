#!/usr/bin/env python3
"""
Fit `broadcast_aug` render parameters to the real crops of one capture domain.

Minimises the style-feature drift in `aug_drift` by the cross-entropy method: sample a
population of parameter vectors, keep the best tenth, refit the sampling Gaussian to them,
repeat. CEM needs far fewer evaluations than differential evolution at this dimensionality,
which matters because one evaluation renders several hundred cards.

Two things keep the result honest:

  common random numbers  every candidate renders the same card scans under the same render
                         seed, so a candidate that scores better really is better and not
                         just luckier. The objective is deterministic given a parameter
                         vector, which is also what CEM assumes.

  fit / holdout split    the real bank is halved. The search only ever sees the fit half;
                         the reported numbers are on the holdout half, under a render seed
                         the search never used. A gap between the two is metric-overfitting,
                         and it is printed rather than hidden.

  python tune_broadcast_aug.py --domain webcam --iters 12 --pop 40
  python tune_broadcast_aug.py --domain tournament --no-defects
"""
import argparse
import glob
import json
import os
import random
import time

import cv2
import numpy as np

import broadcast_aug
from aug_drift import FEATURES, drift_report, feature_matrix, objective, style_features

BANK = os.path.expanduser("~/data/aug_match/real")
PROFILE_DIR = broadcast_aug.PROFILE_DIR

# Search bounds per tunable. Deliberately wider than the hand-tuned defaults so the fit can
# move a magnitude that was guessed, but still inside what the physical effect can mean
# (a probability stays in [0, 1], a JPEG quality in [5, 100]).
SPACE = {
    "sleeve_t_lo": (0.0, 0.04), "sleeve_t_hi": (0.01, 0.10),
    "sleeve_dark_p": (0.0, 1.0),
    # Real card height spans 53-580 px on broadcast and 192-1339 px on the overhead webcam,
    # so the upper bound has to reach far past the 80-200 px the broadcast default assumes.
    # Scans are 1185 px tall, so even the top of this range is still a downscale.
    "card_h_lo": (30, 400), "card_h_hi": (60, 800),
    # Negative padding lets the box cut into the card, which is what puts the printed border
    # at the crop edge the way a tight OBB box does (the `border_edge` gap).
    "pad_lo": (-0.15, 0.08), "pad_hi": (-0.05, 0.25),
    "jitter": (0.0, 0.14),
    "pad_aniso": (0.0, 1.0), "pad_jit_lo": (-0.30, 0.0), "pad_jit_hi": (0.0, 0.30),
    # Mean-shift parameters: without these the fit can only match the spread of the aspect
    # ratio and the colour balance, never their centre (see broadcast_aug.DEFAULTS).
    "pad_y_delta": (-0.18, 0.22),
    "gain_b_mul": (0.75, 1.35), "gain_r_mul": (0.75, 1.35),
    "neighbour_p": (0.0, 0.8), "neighbour_f_lo": (0.02, 0.25), "neighbour_f_hi": (0.05, 0.45),
    "gain_lo": (0.4, 1.0), "gain_hi": (1.0, 1.8),
    "gamma_lo": (0.4, 1.0), "gamma_hi": (1.0, 2.2),
    "contrast_lo": (0.3, 1.0), "contrast_hi": (0.7, 1.6),
    "bright_lo": (-60, 0), "bright_hi": (0, 60),
    "sat_lo": (0.0, 1.0), "sat_hi": (0.6, 1.6),
    "tint_p": (0.0, 0.8),
    "haze_mul_lo": (0.5, 1.0), "haze_mul_hi": (0.8, 1.3),
    "haze_add_lo": (0.0, 30.0), "haze_add_hi": (0.0, 80.0),
    "glow_p": (0.0, 0.8), "glow_amp_lo": (0, 100), "glow_amp_hi": (40, 220),
    "blur_p": (0.0, 1.0), "blur_sigma_lo": (0.0, 1.2), "blur_sigma_hi": (0.3, 3.5),
    "mblur_p": (0.0, 0.7),
    "noise_lo": (0.0, 6.0), "noise_hi": (0.5, 20.0),
    "jpeg_q_lo": (5, 60), "jpeg_q_hi": (30, 100),
    "grain_p": (0.0, 1.0), "grain_amp_lo": (0.0, 8.0), "grain_amp_hi": (0.0, 28.0),
    "grain_coarse_lo": (0.0, 1.0), "grain_coarse_hi": (0.0, 1.0),
    "sharpen_p": (0.0, 1.0), "sharpen_amp_lo": (0.0, 1.5), "sharpen_amp_hi": (0.0, 3.5),
    "sharpen_sigma_lo": (0.3, 2.0), "sharpen_sigma_hi": (0.8, 4.0),
    "washout_p": (0.0, 0.6), "toploader_p": (0.0, 0.8),
    "hand_p": (0.0, 0.4), "streak_p": (0.0, 0.8),
    "trunc_p": (0.0, 0.4),
}
# A `<name>_lo`/`<name>_hi` pair is searched as a centre and a half-width rather than as two
# independent bounds. Two reasons: a narrow distribution is then one coordinate (half -> 0)
# instead of a coincidence between two, which matters because over-dispersion is the main
# residual error; and the search no longer has to move both bounds in step just to shift a
# centre, which is most of what it was spending its budget on.
PAIRS = sorted({k[:-3] for k in SPACE if k.endswith("_lo") and k[:-3] + "_hi" in SPACE})
SCALARS = sorted(k for k in SPACE
                 if not (k.endswith("_lo") and k[:-3] + "_hi" in SPACE)
                 and not (k.endswith("_hi") and k[:-3] + "_lo" in SPACE))

_RANGE = {p: (min(SPACE[p + "_lo"][0], SPACE[p + "_hi"][0]),
              max(SPACE[p + "_lo"][1], SPACE[p + "_hi"][1])) for p in PAIRS}

KEYS = [f"{p}_mid" for p in PAIRS] + [f"{p}_half" for p in PAIRS] + SCALARS
LO = np.array([_RANGE[p][0] for p in PAIRS]
              + [0.0] * len(PAIRS)
              + [SPACE[k][0] for k in SCALARS], np.float64)
HI = np.array([_RANGE[p][1] for p in PAIRS]
              + [(_RANGE[p][1] - _RANGE[p][0]) / 2 for p in PAIRS]
              + [SPACE[k][1] for k in SCALARS], np.float64)


def _vec_to_cfg(v):
    """Unit-cube vector -> parameter dict, expanding each (centre, half-width) to lo/hi."""
    vals = LO + np.clip(v, 0, 1) * (HI - LO)
    out = {}
    n = len(PAIRS)
    for i, p in enumerate(PAIRS):
        mid, half = vals[i], vals[n + i]
        a, b = _RANGE[p]
        out[p + "_lo"] = float(np.clip(mid - half, a, b))
        out[p + "_hi"] = float(np.clip(mid + half, a, b))
    for j, k in enumerate(SCALARS):
        out[k] = float(vals[2 * n + j])
    return out


def _cfg_to_vec(cfg):
    raw = []
    for p in PAIRS:
        lo = cfg.get(p + "_lo", broadcast_aug.DEFAULTS[p + "_lo"])
        hi = cfg.get(p + "_hi", broadcast_aug.DEFAULTS[p + "_hi"])
        raw.append((lo + hi) / 2)
    for p in PAIRS:
        lo = cfg.get(p + "_lo", broadcast_aug.DEFAULTS[p + "_lo"])
        hi = cfg.get(p + "_hi", broadcast_aug.DEFAULTS[p + "_hi"])
        raw.append(abs(hi - lo) / 2)
    for k in SCALARS:
        raw.append(cfg.get(k, broadcast_aug.DEFAULTS[k]))
    return np.clip((np.array(raw, np.float64) - LO) / np.maximum(HI - LO, 1e-12), 0, 1)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
MIN_CONF = 0.70


def sessions(domain, min_conf=MIN_CONF):
    """{session -> [crop path]}, one entry per distinct recording.

    Keyed by (basename, byte size) rather than by path, because the repo keeps byte-identical
    copies of some recordings in two places — recordings/duel_20261209_2320_clean.mp4 and
    final-footage/clean/duel_20261209_2320_clean.mp4 have the same md5. They are separate
    files, not symlinks, so realpath does not collapse them, and treating them as two
    sessions would let a "held-out" session be a copy of the fitted one.
    """
    import collections
    d = os.path.join(BANK, domain)
    ledger = os.path.join(BANK, f"{domain}.jsonl")
    out = collections.defaultdict(list)
    if not os.path.exists(ledger):
        return out
    sizes = {}
    for line in open(ledger):
        r = json.loads(line)
        if r["conf"] < min_conf:
            continue
        p = os.path.join(d, r["file"])
        if not os.path.exists(p):
            continue
        v = r["video"]
        if v not in sizes:
            try:
                sizes[v] = os.path.getsize(v)
            except OSError:
                sizes[v] = -1
        out[(os.path.basename(v), sizes[v])].append(p)
    return out


def split_sessions(domain, holdout_frac=0.25, seed=0, min_conf=MIN_CONF):
    """(fit paths, holdout paths, held-out session names).

    Whole recordings go to one side or the other. A render belongs to no real session, so
    the only honest check is against a camera the profile was never fitted to — two real
    webcam sessions differ from each other far more than two random halves of the pooled
    bank do, which is what a random split would have measured.

    Sessions are taken until holdout_frac of the crops are held out, because the domains are
    shaped differently: the webcam bank is 5 long recordings, the tournament bank is 256
    clips of ~9 crops each, so "hold out one recording" means 20% in one and 0.4% in the
    other.
    """
    ss = sessions(domain, min_conf)
    if not ss:
        return [], [], []
    names = sorted(ss)
    total = sum(len(ss[v]) for v in names)
    if len(names) < 2:
        # One recording only: nothing can be held out, and saying so beats quietly
        # validating on the footage the profile was fitted to.
        return sorted(p for v in names for p in ss[v]), [], []
    order = list(names)
    random.Random(seed).shuffle(order)
    held, n_held = [], 0
    for v in order:
        if n_held >= holdout_frac * total and held:
            break
        held.append(v)
        n_held += len(ss[v])
    if len(held) == len(names):           # never hand back an empty fit set
        held = held[:-1]
    held_set = set(held)
    fit = sorted(p for v in names if v not in held_set for p in ss[v])
    hold = sorted(p for v in held for p in ss[v])
    return fit, hold, [v[0] for v in held]


def real_paths(domain, min_conf=MIN_CONF):
    """Bank crops above a detector-confidence floor.

    The floor is not about detection quality, it is about what the reference distribution
    contains: below ~0.5 the overhead-webcam boxes are faces, sleeves, a blank wall and
    hands, and tuning a card renderer to match those would be tuning it to the wrong thing.
    Above ~0.9 the crops are all genuine cards. It costs ~14% of the webcam bank and ~3% of
    the duel bank.
    """
    d = os.path.join(BANK, domain)
    ledger = os.path.join(BANK, f"{domain}.jsonl")
    if not os.path.exists(ledger):
        return sorted(glob.glob(os.path.join(d, "*.png")))
    keep = []
    for line in open(ledger):
        r = json.loads(line)
        if r["conf"] >= min_conf:
            p = os.path.join(d, r["file"])
            if os.path.exists(p):
                keep.append(p)
    return sorted(keep)


def load_paths(paths, n, seed):
    """Style features of up to n of these crops, plus their native heights."""
    paths = list(paths)
    random.Random(seed).shuffle(paths)
    paths = paths[:n]
    imgs, hws = [], []
    for p in paths:
        im = cv2.imread(p)
        if im is not None:
            imgs.append(im)
            hws.append(im.shape[:2])
    return feature_matrix(imgs, hws), np.array([h for h, _ in hws])


def load_real(domain, n, seed, min_conf=MIN_CONF):
    """Style features of n real crops, plus their native heights."""
    d = os.path.join(BANK, domain)
    paths = real_paths(domain, min_conf)
    if not paths:
        raise SystemExit(f"no crops in {d} — run build_crop_banks.py --domain {domain}")
    random.Random(seed).shuffle(paths)
    paths = paths[:n]
    imgs, hws = [], []
    for p in paths:
        im = cv2.imread(p)
        if im is not None:
            imgs.append(im)
            hws.append(im.shape[:2])
    return feature_matrix(imgs, hws), np.array([h for h, _ in hws])


def render_features(cfg, scans, defects, seed):
    """Render every scan under one config and return its style features.

    Seeding both RNGs here is what makes the objective deterministic: two candidates differ
    only by their parameters, never by which backgrounds or draws they happened to get.
    """
    random.seed(seed)
    np.random.seed(seed)
    out = []
    for im in scans:
        r = broadcast_aug.broadcast(im, defects=defects, cfg=cfg)
        out.append(style_features(r))
    return np.array([[r[k] for k in FEATURES] for r in out], np.float32)


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------
def cem(real_fit, scans, defects, iters, pop, elite_frac, seed, init_vec, init_sigma, log):
    rng = np.random.default_rng(seed)
    mu = init_vec.copy()
    sigma = np.full(len(KEYS), init_sigma)
    n_elite = max(3, int(pop * elite_frac))
    best = (np.inf, mu.copy(), None)

    for it in range(iters):
        # The incumbent is re-evaluated each generation so the elite set always contains the
        # best point found so far, which keeps CEM from drifting off a good mean.
        cand = np.clip(rng.normal(mu, sigma, (pop, len(KEYS))), 0, 1)
        cand[0] = mu
        scores = []
        t0 = time.time()
        for v in cand:
            syn = render_features(_vec_to_cfg(v), scans, defects, seed)
            obj, w1, acc = objective(real_fit, syn, seed=seed)
            scores.append(obj)
        scores = np.array(scores)
        order = np.argsort(scores)
        elite = cand[order[:n_elite]]
        mu = elite.mean(0)
        # Keep a floor under sigma or CEM collapses onto its first good point.
        sigma = np.maximum(elite.std(0), 0.02)
        if scores[order[0]] < best[0]:
            best = (float(scores[order[0]]), cand[order[0]].copy(), None)
        log(f"  gen {it + 1:2d}/{iters}  best {scores[order[0]]:.4f}  "
            f"mean {scores.mean():.4f}  incumbent {best[0]:.4f}  "
            f"[{time.time() - t0:.0f}s]")
    return best[1], best[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True)
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--pop", type=int, default=40)
    ap.add_argument("--elite-frac", type=float, default=0.2)
    ap.add_argument("--n-real", type=int, default=1200, help="real crops, split fit/holdout")
    ap.add_argument("--n-render", type=int, default=400, help="renders per evaluation")
    ap.add_argument("--bg-subset", type=int, default=1500,
                    help="background patches held in RAM (see broadcast_aug.set_bg_subset)")
    ap.add_argument("--defects", dest="defects", action="store_true", default=True)
    ap.add_argument("--no-defects", dest="defects", action="store_false")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-sigma", type=float, default=0.25)
    ap.add_argument("--card-db", default="./cardDatabaseFull")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    os.makedirs(PROFILE_DIR, exist_ok=True)
    broadcast_aug.set_bg_subset(a.bg_subset, seed=a.seed)

    real_X, real_h = load_real(a.domain, a.n_real, a.seed)
    cut = len(real_X) // 2
    real_fit, real_hold = real_X[:cut], real_X[cut:]
    print(f"[{a.domain}] {len(real_X)} real crops  (fit {len(real_fit)} / holdout {len(real_hold)}), "
          f"native height p10/p50/p90 = {np.percentile(real_h, 10):.0f}/"
          f"{np.percentile(real_h, 50):.0f}/{np.percentile(real_h, 90):.0f} px", flush=True)

    scan_paths = sorted(glob.glob(os.path.join(a.card_db, "*", "*.jpg")))
    scans = [cv2.imread(p) for p in random.Random(a.seed).sample(scan_paths, a.n_render)]
    scans = [s for s in scans if s is not None]
    print(f"  {len(scans)} card scans held fixed across every evaluation", flush=True)

    # Baseline: today's hand-tuned parameters, scored the same way.
    base_cfg = dict(broadcast_aug.DEFAULTS)
    base_syn_fit = render_features(base_cfg, scans, a.defects, a.seed)
    b_obj, b_w1, b_acc = objective(real_fit, base_syn_fit, seed=a.seed)
    print(f"  baseline (DEFAULTS): objective {b_obj:.4f}  mean_w1_sigma {b_w1:.4f}  "
          f"c2st {b_acc * 100:.1f}%", flush=True)

    # Start CEM at the defaults, but move the card-size range onto the measured one first:
    # it is the one parameter whose target is directly observable, and starting it right
    # saves the search from spending generations on it.
    init = _cfg_to_vec(base_cfg)
    seeded = dict(base_cfg)
    seeded["card_h_lo"] = float(np.percentile(real_h, 5))
    seeded["card_h_hi"] = float(np.percentile(real_h, 95))
    init = _cfg_to_vec(seeded)

    print(f"  searching {len(KEYS)} parameters, {a.pop} per generation", flush=True)
    best_vec, best_obj = cem(real_fit, scans, a.defects, a.iters, a.pop, a.elite_frac,
                             a.seed, init, a.init_sigma, lambda s: print(s, flush=True))
    best_cfg = _vec_to_cfg(best_vec)

    # Validation: holdout half of the real bank, and a render seed the search never saw.
    val_seed = a.seed + 9973
    rep_before = drift_report(real_hold, render_features(base_cfg, scans, a.defects, val_seed))
    rep_after = drift_report(real_hold, render_features(best_cfg, scans, a.defects, val_seed))

    print(f"\n{'─' * 74}\n  {a.domain}: holdout real crops vs renders, unseen render seed\n{'─' * 74}")
    print(f"  {'metric':<22}{'before':>14}{'after':>14}{'change':>14}")
    for k, fmt in [("c2st", "{:.3f}"), ("c2st_auc", "{:.3f}"), ("mean_w1_sigma", "{:.3f}"),
                   ("max_w1_sigma", "{:.3f}"), ("mean_ks", "{:.3f}"), ("energy", "{:.4f}")]:
        bf, af = rep_before[k], rep_after[k]
        print(f"  {k:<22}{fmt.format(bf):>14}{fmt.format(af):>14}"
              f"{(af - bf) / abs(bf) * 100 if bf else 0:>13.1f}%")

    print(f"\n  worst remaining features (holdout, after):")
    for d in rep_after["per_feature"][:8]:
        print(f"    {d['feature']:<18} w1/sigma {d['w1_sigma']:.3f}  ks {d['ks']:.3f}  "
              f"real {d['real_mean']:.3f}±{d['real_std']:.3f}  syn {d['syn_mean']:.3f}±{d['syn_std']:.3f}")

    out = a.out or os.path.join(PROFILE_DIR, f"{a.domain}.json")
    changed = {k: round(v, 5) for k, v in best_cfg.items()
               if abs(v - broadcast_aug.DEFAULTS[k]) > 1e-9}
    with open(out, "w") as fh:
        json.dump({
            "domain": a.domain,
            "defects": a.defects,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "search": {"iters": a.iters, "pop": a.pop, "n_real": len(real_X),
                       "n_render": len(scans), "seed": a.seed, "fit_objective": best_obj},
            "metrics_holdout": {"before": {k: rep_before[k] for k in
                                           ("c2st", "c2st_auc", "mean_w1_sigma", "mean_ks", "energy")},
                                "after": {k: rep_after[k] for k in
                                          ("c2st", "c2st_auc", "mean_w1_sigma", "mean_ks", "energy")}},
            "params": {k: round(v, 5) for k, v in best_cfg.items()},
            "changed_from_defaults": changed,
            "per_feature_after": rep_after["per_feature"],
        }, fh, indent=2)
    print(f"\n  profile -> {out}")


if __name__ == "__main__":
    main()
