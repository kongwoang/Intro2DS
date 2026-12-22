#!/usr/bin/env python3
"""How much of Lambda could the residual size gap between a policy and its control explain?

The random-removal arms plus the baselines are themselves a dose-response curve for random
removal: same pipeline, same seeds, different amounts of data. Mean EF@1% is regressed on
log10(activity records) over those arms, and the slope converts the policy/control size gap
into EF@1% points. No third-party packages.

Usage:  python3 scripts/sizecurve_pure.py [path/to/data_dir]
"""
import csv, math, statistics as st, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats_pure import S, DU, DE, boot, lam  # noqa: E402

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else (
    Path(__file__).resolve().parent.parent / "data")
POST = {r["arm"]: r for r in csv.DictReader(open(DATA / "post_filter_sizes.csv"))}
BASE = 581024          # activity records surviving the published filter, before any policy

CTRL = {"baseline": (BASE, ("baseline", "baseline_s2"))}
for a in POST:
    CTRL[a] = (int(POST[a]["control_records"]),
               tuple(f"{a}_matched{s}" for s in ("", "_s2", "_s3") if (f"{a}_matched{s}", DU) in S))


def linfit(x, y):
    mx, my = st.fmean(x), st.fmean(y)
    sxx = sum((a - mx) ** 2 for a in x)
    b = sum((a - mx) * (c - my) for a, c in zip(x, y)) / sxx
    return b, my - b * mx


def arm_mean(arms, ts):
    return st.fmean(st.fmean(v["ef1"] for v in S[a, ts].values()) for a in arms)


def fit(ts):
    x = [math.log10(n) for n, _ in CTRL.values()]
    y = [arm_mean(arms, ts) for _, arms in CTRL.values()]
    b, a0 = linfit(x, y)
    res = [c - (a0 + b * a) for a, c in zip(x, y)]
    rsd = (sum(r * r for r in res) / (len(x) - 2)) ** 0.5
    loo = [linfit([a for j, a in enumerate(x) if j != i], [c for j, c in enumerate(y) if j != i])[0]
           for i in range(len(x))]
    return b, a0, rsd, min(loo), max(loo), x, y


for ts, nm in ((DU, "DUD-E"), (DE, "DEKOIS 2.0")):
    b, a0, rsd, lmin, lmax, x, y = fit(ts)
    print(f"\n== {nm}: dose-response of random removal")
    for (n, arms), xi, yi in zip(CTRL.values(), x, y):
        print(f"   {arms[0]:22s} N={n:7d}  EF@1% {yi:6.2f}   fit {a0 + b * xi:6.2f}   seeds={len(arms)}")
    print(f"   slope {b:+.2f} EF@1% per decade of records "
          f"(leave-one-out {lmin:+.2f}..{lmax:+.2f}), residual SD {rsd:.2f}")
    for a in ("ligandish_matched", "time_matched"):
        # average over the seeds available on each side before differencing, as in the text
        bs = [x for x in ("baseline", "baseline_s2") if (x, ts) in S]
        ms = [x for x in (a, f"{a}_s2", f"{a}_s3") if (x, ts) in S]
        keys = sorted(S[bs[0], ts])
        dd = [st.fmean(S[u, ts][t]["ef1"] for u in bs) - st.fmean(S[v, ts][t]["ef1"] for v in ms)
              for t in keys]
        lo, hi = boot(dd)
        cut = 100 * (1 - CTRL[a.replace("_matched", "")][0] / BASE)
        print(f"   baseline - {a:18s} {st.fmean(dd):+5.2f} [{lo:+.2f}, {hi:+.2f}]"
              f"   ({cut:.0f}% fewer records)")
    print(f"   {'policy':10s} {'N_pol':>7s} {'N_ctl':>7s} {'gap':>7s} {'Lambda':>7s}"
          f" {'size corr':>10s} {'Lambda_adj':>11s}")
    for p in ("ligandish", "protein30", "pocket", "all", "time"):
        seeds = [f"{p}{s}" for s in ("", "_s2", "_s3") if (f"{p}{s}", ts) in S]
        L = st.fmean(lam(s, ts)[0] for s in seeds)
        npol, nctl = int(POST[p]["policy_records"]), int(POST[p]["control_records"])
        corr = b * (math.log10(npol) - math.log10(nctl))
        print(f"   {p:10s} {npol:7d} {nctl:7d} {100 * (nctl / npol - 1):+6.1f}%"
              f" {L:7.2f} {corr:+10.2f} {L + corr:11.2f}")
