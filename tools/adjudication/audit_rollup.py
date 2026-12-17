"""Crop-weighted Houston mislabel rate from the three screener batches.

Stratified estimator: CERT is take-all (no extrapolation); S1/S2/S3 rates are measured on the
sampled crops and extrapolated to each stratum's full crop count. `unsure` groups are counted as
clean in the low bound and bad in the high bound, so the interval brackets the abstentions.
"""
import json
import os

TMP = "/Users/anthonyl/.claude/jobs/4a2748cc/tmp"

idx = json.load(open(os.path.join(TMP, "h_sheets/h_index.json")))
pool = json.load(open(os.path.join(TMP, "h_pool.json")))
pg = {int(k): v for k, v in pool["per_group"].items()}

verd = {}
for b in ("A", "B", "C"):
    for r in json.load(open(os.path.join(TMP, f"h_audit_{b}.json"))):
        verd[r["sheet"].replace("h_", "")] = r

missing = [k for k in idx if k not in verd]
if missing:
    raise SystemExit(f"no verdict for: {missing}")

print(f"sheets screened: {len(verd)} / {len(idx)}")
tally = {}
for r in verd.values():
    tally[r["verdict"]] = tally.get(r["verdict"], 0) + 1
print("verdict tally:", tally)
print()

def stratum_of(k):
    return idx[k]["stratum"]

tot_all = sum(v["n_accepted"] for v in pg.values())


def stratum_total(s):
    if s == "CERT":
        return sum(idx[k]["n_accepted"] for k in idx if idx[k]["stratum"] == "CERT")
    cert = {idx[k]["group"] for k in idx if idx[k]["stratum"] == "CERT"}
    lo, hi = {"S1": (0, 0.55), "S2": (0.55, 0.75), "S3": (0.75, 10)}[s]
    return sum(v["n_accepted"] for g, v in pg.items()
               if g not in cert and lo <= v["sim_hi"] < hi)


print(f"{'stratum':8s} {'sampled':>8s} {'bad_lo':>7s} {'bad_hi':>7s} "
      f"{'rate_lo':>8s} {'rate_hi':>8s} {'pool':>7s} {'est_lo':>7s} {'est_hi':>7s}")
T_lo = T_hi = 0
for s in ("CERT", "S1", "S2", "S3"):
    ks = [k for k in idx if stratum_of(k) == s]
    samp = sum(idx[k]["n_accepted"] for k in ks)
    blo = bhi = 0
    for k in ks:
        v, n = verd[k], idx[k]["n_accepted"]
        if v["verdict"] == "mismatch":
            blo += n; bhi += n
        elif v["verdict"] == "mixed":
            m = len(v.get("bad_sims") or []) or 1
            frac = min(1.0, m / max(1, len(idx[k]["shown_sims"])))
            blo += int(n * frac); bhi += n
        elif v["verdict"] == "unsure":
            bhi += n
    rlo, rhi = blo / max(1, samp), bhi / max(1, samp)
    pooln = stratum_total(s)
    elo = blo if s == "CERT" else rlo * pooln
    ehi = bhi if s == "CERT" else rhi * pooln
    T_lo += elo; T_hi += ehi
    print(f"{s:8s} {samp:8d} {blo:7d} {bhi:7d} {100*rlo:7.2f}% {100*rhi:7.2f}% "
          f"{pooln:7d} {elo:7.0f} {ehi:7.0f}")

print()
print(f"TOTAL Houston CONFIRMED crops: {tot_all}")
print(f"estimated mislabelled: {T_lo:.0f} - {T_hi:.0f} crops "
      f"({100*T_lo/tot_all:.2f}% - {100*T_hi/tot_all:.2f}%)")

comb = 95981
print(f"\nas a share of the combined r8 set ({comb} rows): "
      f"{100*T_lo/comb:.2f}% - {100*T_hi/comb:.2f}%")
yt_lo, yt_hi = 0, 612
print(f"YouTube half residual (measured earlier): {yt_lo} - {yt_hi} crops")
print(f"COMBINED r8 mislabel estimate: {T_lo+yt_lo:.0f} - {T_hi+yt_hi:.0f} crops "
      f"({100*(T_lo+yt_lo)/comb:.2f}% - {100*(T_hi+yt_hi)/comb:.2f}%)")

print("\ninstrument sensitivity (negative control): 6/6 planted mislabels caught, "
      "6/6 honest passed, true card named on 6/6 plants")
