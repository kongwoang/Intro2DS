#!/usr/bin/env python3
"""Recompute every retraining number quoted in the final report, with no third-party packages.

Lambda_R(T) = m(T | control) - m(T | policy): the baseline cancels, so a replicate seed needs
only the policy arm and its own control. Intervals are a percentile bootstrap over benchmark
targets, 10,000 resamples, fixed seed.

Usage:  python3 scripts/stats_pure.py [path/to/per_target_arms.csv]
"""
import csv, random, statistics as st, sys
from collections import defaultdict
from pathlib import Path

SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else (
    Path(__file__).resolve().parent.parent / "data" / "per_target_arms.csv")

S = defaultdict(dict)
for r in csv.DictReader(open(SRC)):
    S[r["arm"], r["testset"]][r["target"]] = {k: float(r[k]) for k in ("ef1", "bedroc", "auroc", "n_actives")}

DU, DE = "eval/DUDE", "eval/DEKOIS"


def control_of(arm):
    base, seed = (arm[:-3], arm[-3:]) if arm[-3:] in ("_s2", "_s3") else (arm, "")
    return f"{base}_matched{seed}"


def paired(policy, testset, metric="ef1"):
    P, C = S[policy, testset], S[control_of(policy), testset]
    keys = sorted(set(P) & set(C))
    return [C[t][metric] - P[t][metric] for t in keys], \
           [P[t][metric] for t in keys], [C[t][metric] for t in keys], keys


def boot(d, n=10000, seed=0):
    rng = random.Random(seed)
    k = len(d)
    means = sorted(st.fmean(rng.choices(d, k=k)) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def lam(policy, testset, metric="ef1"):
    d, p, c, keys = paired(policy, testset, metric)
    lo, hi = boot(d)
    return st.fmean(d), lo, hi, len(keys), st.fmean(p), st.fmean(c), d


def pearson(x, y):
    mx, my = st.fmean(x), st.fmean(y)
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    den = (sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y)) ** 0.5
    return num / den if den else float("nan")


def spearman(x, y):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    rx, ry = rank(x), rank(y)
    mx, my = st.fmean(rx), st.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float("nan")


POLICIES = ("ligandish", "protein30", "pocket", "all", "time")
SEEDS = {"ligandish": ("", "_s2", "_s3"), "pocket": ("", "_s2"), "all": ("", "_s2"),
         "protein30": ("",), "time": ("",)}

if __name__ == "__main__":
    for ts, name in ((DU, "DUD-E"), (DE, "DEKOIS")):
        print(f"\n===== {name}")
        for a in ("baseline", "baseline_s2"):
            if S[a, ts]:
                print(f"  {a:12s} EF@1% {st.fmean(v['ef1'] for v in S[a, ts].values()):6.2f}  "
                      f"n={len(S[a, ts])}")
        base = st.fmean(v["ef1"] for v in S["baseline", ts].values())
        print(f"  {'policy':<16}{'arm':>7}{'ctrl':>7}{'drop':>7}{'cdrop':>7}"
              f"{'Lambda':>8}  95% CI          n   neg")
        for pol in POLICIES:
            for sfx in SEEDS[pol]:
                arm = pol + sfx
                if not S[arm, ts]:
                    continue
                L, lo, hi, n, p, c, d = lam(arm, ts)
                print(f"  {arm:<16}{p:7.2f}{c:7.2f}{base - p:7.2f}{base - c:7.2f}"
                      f"{L:8.2f}  [{lo:6.2f},{hi:6.2f}] {n:4d} {sum(1 for x in d if x < 0):5d}")
        # seed stability
        for pol in ("ligandish", "pocket", "all"):
            vals = [lam(pol + s, ts)[0] for s in SEEDS[pol]]
            print(f"  seeds {pol:<11} " + "  ".join(f"{v:6.2f}" for v in vals) +
                  f"   mean {st.fmean(vals):6.2f}  SD {st.stdev(vals):5.2f}"
                  f"  spread {max(vals) - min(vals):5.2f}")
        # per-target spread and cross-policy correlation, seed 1
        dl = {p: lam(p, ts)[6] for p in POLICIES}
        print(f"  Lambda_all per target: min {min(dl['all']):.1f} max {max(dl['all']):.1f} "
              f"median {st.median(dl['all']):.1f}")
        for a, b in (("ligandish", "pocket"), ("all", "pocket"), ("all", "ligandish"),
                     ("protein30", "pocket"), ("time", "all")):
            ka, kb = paired(a, ts)[3], paired(b, ts)[3]
            common = sorted(set(ka) & set(kb))
            xa = {t: v for t, v in zip(ka, dl[a])}
            xb = {t: v for t, v in zip(kb, dl[b])}
            u, v = [xa[t] for t in common], [xb[t] for t in common]
            print(f"  corr {a:>10} vs {b:<10} Spearman {spearman(u, v):+.3f}  Pearson {pearson(u, v):+.3f}"
                  f"  (n={len(common)})")
        # other metrics, aggregate policy only
        for pol in ("ligandish", "pocket", "all"):
            out = []
            for m in ("bedroc", "auroc"):
                L, lo, hi, *_ = lam(pol, ts, m)
                out.append(f"{m} {L:+.3f} [{lo:+.3f},{hi:+.3f}]")
            print(f"  {pol:<12} " + " | ".join(out))

    # ---- temporal test set: the same 71 DUD-E targets, original and post-2019 actives
    PR = "eval_prospective/DUDE"
    K = sorted(set(S["baseline", PR]) & set(S["time", PR]) & set(S["time_matched", PR]))
    print(f"\n===== temporal test set, {len(K)} DUD-E targets with >=30 post-2019 actives")
    print(f"  {'arm':<14}{'orig EF@1%':>12}{'new EF@1%':>12}{'orig-new':>10}")
    for a in ("baseline", "time", "time_matched"):
        o = [S[a, DU][t]["ef1"] for t in K]
        p = [S[a, PR][t]["ef1"] for t in K]
        d = [x - y for x, y in zip(o, p)]
        lo, hi = boot(d)
        print(f"  {a:<14}{st.fmean(o):12.2f}{st.fmean(p):12.2f}{st.fmean(d):+10.2f}  [{lo:+.2f},{hi:+.2f}]")
    for m in ("ef1", "bedroc", "auroc"):
        rows = {}
        for ts2, nm in ((DU, "original"), (PR, "post-2019")):
            d = [S["time_matched", ts2][t][m] - S["time", ts2][t][m] for t in K]
            lo, hi = boot(d)
            rows[nm] = (st.fmean(d), lo, hi, sum(1 for x in d if x > 0))
            print(f"  {m:6s} {nm:10s} control - time {st.fmean(d):+7.3f}  [{lo:+.3f},{hi:+.3f}]"
                  f"  lower under time on {rows[nm][3]}/{len(K)}")
        dd = [(S["time_matched", PR][t][m] - S["time", PR][t][m])
              - (S["time_matched", DU][t][m] - S["time", DU][t][m]) for t in K]
        lo, hi = boot(dd)
        print(f"  {m:6s} {'difference in differences':<24} {st.fmean(dd):+7.3f}  [{lo:+.3f},{hi:+.3f}]")
