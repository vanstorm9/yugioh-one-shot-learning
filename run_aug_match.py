#!/usr/bin/env python3
"""
End-to-end: measure the augmentation gap per domain, fit a profile for each, re-measure.

One process for the whole pipeline, because the machine this runs on is usually busy with a
fine-tune and the admission cost of starting work is paid per process. It also waits for free
memory between stages rather than competing for it — `--min-free-gb` is checked before each
domain, and the run simply idles until the box has room.

  python run_aug_match.py --domains webcam duel tournament
  python run_aug_match.py --domains webcam --iters 8 --pop 24
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time

import cv2
import numpy as np

import broadcast_aug
from aug_drift import drift_report, null_floor, objective
from tune_broadcast_aug import (KEYS, _cfg_to_vec, _vec_to_cfg, cem, load_paths,
                                real_paths, render_features, split_sessions)

# Tournament broadcasts are filmed; the overhead-webcam defects (hands crossing the frame,
# top-loader washout, long pans) belong to the live capture, so they stay off there.
_MK = ("c2st", "c2st_auc", "mean_w1_sigma", "max_w1_sigma", "mean_ks",
       "max_auc", "mean_auc", "energy")

DEFECTS = {"webcam": True, "duel": True, "tournament": False}


def free_gb():
    """Free + inactive + speculative pages, in GB — what the box could hand out now."""
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = 16384
    vals = {}
    for line in out.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            v = v.strip().rstrip(".")
            if v.isdigit():
                vals[k.strip()] = int(v)
    pages = sum(vals.get(k, 0) for k in
                ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"))
    return pages * page / 1e9


def wait_for_ram(min_free, label, poll=60, limit=7200):
    t0 = time.time()
    while free_gb() < min_free:
        if time.time() - t0 > limit:
            print(f"  [{label}] still short of {min_free} GB after {limit}s — going ahead",
                  flush=True)
            return
        print(f"  [{label}] {free_gb():.1f} GB free, waiting for {min_free} GB", flush=True)
        time.sleep(poll)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", nargs="+", default=["webcam", "duel", "tournament"])
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--pop", type=int, default=28)
    ap.add_argument("--elite-frac", type=float, default=0.2)
    ap.add_argument("--n-real", type=int, default=900)
    ap.add_argument("--n-render", type=int, default=260)
    ap.add_argument("--n-render-val", type=int, default=500)
    ap.add_argument("--bg-subset", type=int, default=500)
    ap.add_argument("--min-free-gb", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-sigma", type=float, default=0.25)
    ap.add_argument("--holdout-frac", type=float, default=0.25,
                    help="share of crops held out, taken as whole recordings")
    ap.add_argument("--init-profile", action="store_true",
                    help="warm-start the search from aug_profiles/<domain>.json")
    ap.add_argument("--card-db", default="./cardDatabaseFull")
    ap.add_argument("--profile-dir", default=None,
                    help="where fitted profiles are written (default aug_profiles/); "
                         "set it to keep a new pass from overwriting the last one")
    ap.add_argument("--summary", default=None)
    a = ap.parse_args()

    if a.profile_dir:
        broadcast_aug.PROFILE_DIR = a.profile_dir
    if not a.summary:
        a.summary = os.path.join(broadcast_aug.PROFILE_DIR, "summary.json")
    os.makedirs(broadcast_aug.PROFILE_DIR, exist_ok=True)
    broadcast_aug.set_bg_subset(a.bg_subset, seed=a.seed)
    print(f"background patches in RAM: {a.bg_subset}", flush=True)

    import glob
    scan_paths = sorted(glob.glob(os.path.join(a.card_db, "*", "*.jpg")))
    rng = random.Random(a.seed)
    fit_scans = [im for im in (cv2.imread(p) for p in rng.sample(scan_paths, a.n_render))
                 if im is not None]
    val_scans = [im for im in (cv2.imread(p) for p in rng.sample(scan_paths, a.n_render_val))
                 if im is not None]
    print(f"scans: {len(fit_scans)} for the search, {len(val_scans)} disjoint for validation",
          flush=True)

    VAL_SEED = a.seed + 9973
    summary = {}
    for domain in a.domains:
        wait_for_ram(a.min_free_gb, domain)
        defects = DEFECTS.get(domain, True)
        fit_paths, hold_paths, held_names = split_sessions(domain, a.holdout_frac, a.seed)
        in_session = not hold_paths
        if in_session:
            # Only one distinct recording exists for this domain (the duel capture), so no
            # camera can be held out. Fall back to a random split and label it, rather than
            # printing an out-of-session number that is nothing of the kind.
            allp = real_paths(domain)
            random.Random(a.seed).shuffle(allp)
            cut = len(allp) // 2
            fit_paths, hold_paths = allp[:cut], allp[cut:]
        real_fit, fit_h = load_paths(fit_paths, a.n_real, a.seed)
        real_hold, real_h = load_paths(hold_paths, a.n_real, a.seed + 1)
        print(f"\n{'=' * 74}\n[{domain}] fit {len(real_fit)} / holdout {len(real_hold)} crops, "
              f"defects={defects}", flush=True)
        print(f"  holdout: {'RANDOM SPLIT, same recording — not an out-of-session test'
                            if in_session else str(len(held_names)) + ' held-out recording(s): '
                            + ', '.join(n[:34] for n in held_names[:3])
                            + ('...' if len(held_names) > 3 else '')}", flush=True)
        print(f"  fitted-side card height p10/p50/p90 = {np.percentile(fit_h, 10):.0f}/"
              f"{np.percentile(fit_h, 50):.0f}/{np.percentile(fit_h, 90):.0f} px\n{'=' * 74}",
              flush=True)
        real_h = fit_h if len(fit_h) else real_h

        base_cfg = dict(broadcast_aug.DEFAULTS)
        b_obj, b_w1, b_acc = objective(real_fit, render_features(base_cfg, fit_scans, defects, a.seed),
                                       seed=a.seed)
        print(f"  baseline on fit half: objective {b_obj:.4f}  w1 {b_w1:.4f}  "
              f"c2st {b_acc * 100:.1f}%", flush=True)

        seeded = dict(base_cfg)
        seeded["card_h_lo"] = float(np.percentile(real_h, 5))
        seeded["card_h_hi"] = float(np.percentile(real_h, 95))
        prev = os.path.join(broadcast_aug.PROFILE_DIR, f"{domain}.json")
        if a.init_profile and os.path.exists(prev):
            # Warm start from an earlier fit. Parameters added since that fit are absent from
            # its JSON and fall back to their defaults, which is what starting them at
            # "off" means.
            seeded.update(json.load(open(prev))["params"])
            print(f"  warm start from {prev}", flush=True)
        init = _cfg_to_vec(seeded)

        t0 = time.time()
        best_vec, best_obj = cem(real_fit, fit_scans, defects, a.iters, a.pop, a.elite_frac,
                                 a.seed, init, a.init_sigma, lambda s: print(s, flush=True))
        best_cfg = _vec_to_cfg(best_vec)
        print(f"  search done in {(time.time() - t0) / 60:.1f} min, fit objective {best_obj:.4f}",
              flush=True)

        # Validation: holdout real crops, disjoint scans, a render seed never used in search.
        rep_b = drift_report(real_hold, render_features(base_cfg, val_scans, defects, VAL_SEED))
        rep_a = drift_report(real_hold, render_features(best_cfg, val_scans, defects, VAL_SEED))
        floor = null_floor(real_hold, seed=a.seed)
        print(f"\n  {'metric':<20}{'before':>12}{'after':>12}{'floor':>12}")
        for k in ("c2st", "c2st_auc", "mean_w1_sigma", "max_w1_sigma", "mean_ks",
                  "max_auc", "mean_auc", "energy"):
            fl = f"{floor[k]:.4f}" if k in floor else "—"
            print(f"  {k:<20}{rep_b[k]:>12.4f}{rep_a[k]:>12.4f}{fl:>12}", flush=True)
        print("  most revealing features that remain:")
        for d in rep_a["per_feature"][:6]:
            print(f"    {d['feature']:<18} auc {d['auc']:.3f}  w1/sigma {d['w1_sigma']:.3f}  "
                  f"real {d['real_mean']:.3f}±{d['real_std']:.3f}  "
                  f"syn {d['syn_mean']:.3f}±{d['syn_std']:.3f}", flush=True)

        out = os.path.join(broadcast_aug.PROFILE_DIR, f"{domain}.json")
        with open(out, "w") as fh:
            json.dump({
                "domain": domain, "defects": defects,
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "search": {"iters": a.iters, "pop": a.pop, "n_fit": len(real_fit),
                           "n_holdout": len(real_hold),
                           "holdout_sessions": held_names,
                           "holdout_is_out_of_session": not in_session,
                           "n_render": len(fit_scans), "seed": a.seed,
                           "fit_objective": best_obj},
                "metrics_holdout": {
                    "before": {k: rep_b[k] for k in _MK},
                    "after": {k: rep_a[k] for k in _MK},
                    "null_floor": floor},
                "params": {k: round(v, 5) for k, v in best_cfg.items()},
                # best_cfg is keyed by the renderer's own <name>_lo/_hi parameters; KEYS is
                # the search's (centre, half-width) coordinates and does not index it.
                "changed_from_defaults": {
                    k: [round(broadcast_aug.DEFAULTS[k], 5), round(v, 5)]
                    for k, v in sorted(best_cfg.items())
                    if abs(v - broadcast_aug.DEFAULTS[k]) > 1e-9},
                "per_feature_after": rep_a["per_feature"],
            }, fh, indent=2)
        print(f"  profile -> {out}", flush=True)
        summary[domain] = {"out_of_session": not in_session, "before": {k: rep_b[k] for k in ("c2st", "mean_w1_sigma", "energy")},
                           "after": {k: rep_a[k] for k in ("c2st", "mean_w1_sigma", "energy")}}

    with open(a.summary, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nsummary -> {a.summary}")
    for d, m in summary.items():
        print(f"  {d:<12} c2st {m['before']['c2st']:.3f} -> {m['after']['c2st']:.3f}   "
              f"w1 {m['before']['mean_w1_sigma']:.3f} -> {m['after']['mean_w1_sigma']:.3f}")


if __name__ == "__main__":
    sys.exit(main())
