#!/usr/bin/env python3
"""
Score an augmentation profile against the real crops of each capture domain.

  python report_aug_drift.py --domain webcam duel tournament
  python report_aug_drift.py --domain webcam --profile webcam --dino

Reports, per domain, the style-feature drift of the hand-tuned DEFAULTS and of a fitted
profile side by side, on real crops the fit never saw and a render seed it never used.

--dino adds DINOv2 FID / MMD / kNN. Read those as a before-vs-after comparison only: the
renders draw on the whole 14k gallery while the real bank shows whatever cards that footage
happened to contain, so part of any absolute embedding gap is card mix, not capture style.
The style features above are built to be insensitive to that; embeddings are not.
"""
import argparse
import glob
import json
import os
import random

import cv2
import numpy as np

import broadcast_aug
from aug_drift import drift_report, fid, knn_two_sample, mmd_rbf, canon, null_floor
from tune_broadcast_aug import load_real, render_features

ap = argparse.ArgumentParser()
ap.add_argument("--domain", nargs="+", default=["webcam", "duel", "tournament"])
ap.add_argument("--profile", default=None,
                help="profile name/path to compare against DEFAULTS (default: the domain's own)")
ap.add_argument("--n-real", type=int, default=1200)
ap.add_argument("--n-render", type=int, default=600)
ap.add_argument("--bg-subset", type=int, default=1500)
ap.add_argument("--dino", action="store_true")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--card-db", default="./cardDatabaseFull")
ap.add_argument("--json-out", default=None)
a = ap.parse_args()

broadcast_aug.set_bg_subset(a.bg_subset, seed=a.seed)
VAL_SEED = a.seed + 9973          # the seed tune_broadcast_aug validates on
scan_paths = sorted(glob.glob(os.path.join(a.card_db, "*", "*.jpg")))
scans = [im for im in (cv2.imread(p) for p in
                       random.Random(a.seed).sample(scan_paths, a.n_render)) if im is not None]

extractor = None
if a.dino:
    from yugioh_utils import DINOv2Extractor, imgArrayToRGBTensor
    import torch
    extractor = DINOv2Extractor()

    def embed(imgs, bs=16):
        out = []
        for i in range(0, len(imgs), bs):
            batch = torch.cat([imgArrayToRGBTensor(canon(im)) for im in imgs[i:i + bs]])
            out.append(extractor.extract(batch))
        return np.concatenate(out).astype(np.float32)

results = {}
for domain in a.domain:
    prof_name = a.profile or domain
    prof_path = prof_name if os.path.isfile(prof_name) else \
        os.path.join(broadcast_aug.PROFILE_DIR, f"{prof_name}.json")
    has_prof = os.path.isfile(prof_path)
    meta = json.load(open(prof_path)) if has_prof else {}
    defects = meta.get("defects", True)

    real_X, real_h = load_real(domain, a.n_real, a.seed)
    hold = real_X[len(real_X) // 2:]            # the half the search never saw

    reps = {"default": drift_report(hold, render_features(dict(broadcast_aug.DEFAULTS),
                                                          scans, defects, VAL_SEED))}
    if has_prof:
        reps["fitted"] = drift_report(hold, render_features(broadcast_aug.load_profile(prof_path),
                                                            scans, defects, VAL_SEED))

    print(f"\n{'═' * 78}")
    print(f"  {domain}  —  {len(hold)} held-out real crops vs {len(scans)} renders"
          f"   (defects={defects})")
    print(f"  real native card height p10/p50/p90: {np.percentile(real_h, 10):.0f}/"
          f"{np.percentile(real_h, 50):.0f}/{np.percentile(real_h, 90):.0f} px")
    print(f"{'═' * 78}")
    floor = null_floor(real_X, seed=a.seed)
    cols = list(reps)
    print(f"  {'metric':<24}" + "".join(f"{c:>15}" for c in cols) + f"{'floor':>15}")
    print(f"  {'':<24}" + "".join(f"{'':>15}" for c in cols) + f"{'(real vs real)':>15}")
    for k in ("c2st", "c2st_auc", "mean_w1_sigma", "max_w1_sigma", "mean_ks", "energy"):
        fl = f"{floor[k]:.4f}" if k in floor else "—"
        print(f"  {k:<24}" + "".join(f"{reps[c][k]:>15.4f}" for c in cols) + f"{fl:>15}")
    reps["_floor"] = floor

    if a.dino:
        from tune_broadcast_aug import real_paths
        real_imgs = []
        rp = real_paths(domain)
        random.Random(a.seed).shuffle(rp)
        for p in rp[:min(400, len(rp))]:
            im = cv2.imread(p)
            if im is not None:
                real_imgs.append(im)
        E_real = embed(real_imgs)
        for c in cols:
            cfg = dict(broadcast_aug.DEFAULTS) if c == "default" else broadcast_aug.load_profile(prof_path)
            random.seed(VAL_SEED); np.random.seed(VAL_SEED)
            syn = [broadcast_aug.broadcast(im, defects=defects, cfg=cfg) for im in scans[:400]]
            E_syn = embed(syn)
            reps[c]["dino"] = {"fid": fid(E_real, E_syn), "mmd": mmd_rbf(E_real, E_syn),
                               "knn": knn_two_sample(E_real, E_syn)}
        print()
        for k in ("fid", "mmd", "knn"):
            print(f"  {'dino_' + k:<24}" + "".join(f"{reps[c]['dino'][k]:>15.4f}" for c in cols))

    worst = reps.get("fitted", reps["default"])["per_feature"][:10]
    print(f"\n  worst features ({'fitted' if has_prof else 'default'}):")
    for dd in worst:
        print(f"    {dd['feature']:<18} w1/sigma {dd['w1_sigma']:.3f}  ks {dd['ks']:.3f}  "
              f"real {dd['real_mean']:.3f}±{dd['real_std']:.3f}  "
              f"syn {dd['syn_mean']:.3f}±{dd['syn_std']:.3f}")
    if not has_prof:
        print(f"\n  (no fitted profile at {prof_path} — DEFAULTS only)")
    results[domain] = {c: {k: v for k, v in reps[c].items()} for c in cols}
    results[domain]["null_floor"] = floor

if a.json_out:
    with open(a.json_out, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\njson -> {a.json_out}")
