#!/usr/bin/env python3
"""Read a submission's B and C arms and report the paired per-target effect, with its control.

Everything else in this repository exists to make two training runs comparable. Nothing in it
computed the comparison, so the first arm to finish would have been read by hand -- which is also
the moment you discover a missing column. This is that reader, written before the first arm lands.

    python scripts/compare_arms.py submissions/05-bindclip

For one benchmark and one metric, with B the arm trained on the released data and C an arm trained
on a variant of it:

    drop_treated  = mean over targets of (B - C_treated)     what removing the neighbours cost
    drop_control  = mean over targets of (B - C_matched)      what removing that many rows cost
    lambda        = drop_treated - drop_control               what removing *those* rows cost

The control is not optional. A variant removes rows, and removing rows costs performance whatever
they were, so the matched arm -- same number of rows, chosen without the leakage criterion -- is
what separates "we deleted the answers" from "we deleted data". A submission with a treated arm and
no matched arm is refused rather than reported.

The interval is a paired bootstrap over targets: one resample of the target index is applied to all
three series at once, so the pairing survives the resampling. It is the spread across targets, not
across training runs; two arms are one sample of the seed, and the seed is worth 4-7 % of this
quantity on our own corpus, which the report says out loud rather than hiding in a CI.
"""
import argparse
import csv
import json
import pathlib
import random
import sys

B_STAGE = "B_retrain_released"
C_STAGE = "C_retrain_variants"
METRICS = ["auroc", "bedroc", "ef_0.005", "ef_0.01", "ef_0.02", "ef_0.05"]
# Fields that have to agree across every arm, because a difference in any of them means the two
# runs differ by more than their training file and the subtraction is no longer attributable.
SAME_ACROSS_ARMS = [("run", "seed"), ("run", "checkpoint_rule"),
                    ("code", "frozen_sha256_file"), ("code", "changes_diff_sha256")]


class Refused(Exception):
    """Something makes the comparison unattributable. Say what, and compute nothing."""


def load_summary(p: pathlib.Path) -> dict:
    if not p.exists():
        raise Refused(f"{p} is missing")
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError as e:
        raise Refused(f"{p} is not valid JSON: {e}")


def read_per_target(path: pathlib.Path) -> dict:
    """target_id -> {metric: float}. Rows with a blank metric are kept as None, not as zero."""
    if not path.exists():
        raise Refused(f"per-target file {path} is missing")
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise Refused(f"per-target file {path} has no rows")
    if "target_id" not in rows[0]:
        raise Refused(f"{path} has no target_id column (header: {', '.join(rows[0])})")
    out = {}
    for r in rows:
        tid = (r.get("target_id") or "").strip()
        if not tid:
            raise Refused(f"{path} has a row with an empty target_id")
        if tid in out:
            raise Refused(f"{path} lists target {tid!r} twice")
        vals = {}
        for m in METRICS:
            v = (r.get(m) or "").strip()
            vals[m] = float(v) if v not in ("", "nan", "NaN") else None
        out[tid] = vals
    return out


def arm_results(sub: pathlib.Path, stage_dir: pathlib.Path, label: str) -> dict:
    """benchmark -> (per-target table, the results entry it came from)."""
    summ = load_summary(stage_dir / "summary.json")
    res = summ.get("results") or []
    if not res:
        raise Refused(f"{label}: summary.json has no results")
    out = {}
    for r in res:
        bench = r.get("benchmark")
        rel = r.get("per_target_csv")
        if not bench or not rel:
            raise Refused(f"{label}: a results entry has no benchmark or no per_target_csv")
        if bench in out:
            raise Refused(f"{label}: benchmark {bench!r} appears twice in results")
        out[bench] = (read_per_target(stage_dir / rel), r)
    return {"summary": summ, "benchmarks": out, "label": label, "dir": stage_dir}


def pair_arms(variant_ids: list) -> list:
    """[(treated, control)] -- the control of X is X_matched, which must be present.

    The naming is the manifest's, not a convention invented here: every variant in
    splits/MANIFEST.json ships as a pair, X and X_matched, built from the same source file.
    """
    present = set(variant_ids)
    treated = sorted(v for v in variant_ids if not v.endswith("_matched"))
    if not treated:
        raise Refused(f"{C_STAGE} holds only matched arms ({', '.join(sorted(present))}); "
                      "there is nothing for them to be the control of")
    pairs = []
    for t in treated:
        ctl = f"{t}_matched"
        if ctl not in present:
            raise Refused(f"variant {t} has no matched control arm ({ctl} is not in {C_STAGE}). "
                          "Removing rows costs performance whatever they were, so without the "
                          "matched arm the difference cannot be attributed to the leakage.")
        pairs.append((t, ctl))
    return pairs


def check_same(arms: list) -> dict:
    """Every arm must agree on seed, checkpoint rule, frozen listing and diff."""
    agreed = {}
    for section, key in SAME_ACROSS_ARMS:
        seen = {}
        for a in arms:
            v = ((a["summary"].get(section) or {}).get(key))
            seen.setdefault(json.dumps(v, sort_keys=True), []).append(a["label"])
        if len(seen) > 1:
            parts = "; ".join(f"{json.loads(k)!r} in {', '.join(v)}" for k, v in seen.items())
            raise Refused(f"{section}.{key} differs across arms: {parts}. B and C must differ by "
                          "their training file and by nothing else.")
        only = next(iter(seen))
        if json.loads(only) is None:
            raise Refused(f"{section}.{key} is missing from every arm; it is what makes the "
                          "comparison attributable")
        agreed[f"{section}.{key}"] = json.loads(only)
    return agreed


def common_targets(series: dict, bench: str) -> list:
    """The target sets must be identical, not merely overlapping."""
    sets = {label: set(tbl) for label, tbl in series.items()}
    first = next(iter(sets.values()))
    for label, s in sets.items():
        if s != first:
            missing = sorted(first - s)[:5]
            extra = sorted(s - first)[:5]
            raise Refused(
                f"{bench}: {label} does not score the same targets as the other arms "
                f"(missing {missing or 'none'}, extra {extra or 'none'}). A paired difference needs "
                "the same targets in every arm; score the same list or say which arm is short.")
    return sorted(first)


def bootstrap(dt: list, dc: list, n_boot: int, seed: int) -> dict:
    """Paired percentile bootstrap: one resample of the targets, applied to both drops at once."""
    n = len(dt)
    rng = random.Random(seed)
    means_t, means_c, means_l = [], [], []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        st = sum(dt[i] for i in idx) / n
        sc = sum(dc[i] for i in idx) / n
        means_t.append(st)
        means_c.append(sc)
        means_l.append(st - sc)

    def ci(xs):
        xs = sorted(xs)
        lo = xs[max(0, int(0.025 * len(xs)) - 1)]
        hi = xs[min(len(xs) - 1, int(0.975 * len(xs)))]
        return [lo, hi]

    return {"drop_treated_ci95": ci(means_t), "drop_control_ci95": ci(means_c),
            "lambda_ci95": ci(means_l)}


def compare(sub: pathlib.Path, out_dir: pathlib.Path, n_boot: int, seed: int) -> dict:
    b = arm_results(sub, sub / B_STAGE, "B")
    cdir = sub / C_STAGE
    if not cdir.is_dir():
        raise Refused(f"{cdir} is missing")
    # Never treat our own output as an arm. The first version wrote the comparison into
    # C_retrain_variants/comparison, so the second run on the same submission read it back as a
    # variant with no summary.json and refused. A real submission would have hit that on its
    # second run, after the expensive part.
    out_resolved = out_dir.resolve()
    variant_dirs = {d.name: d for d in sorted(cdir.iterdir())
                    if d.is_dir() and not d.name.startswith(".")
                    and d.resolve() != out_resolved}
    if not variant_dirs:
        raise Refused(f"{C_STAGE} has no variant subdirectory")
    arms = {name: arm_results(sub, d, f"C/{name}") for name, d in variant_dirs.items()}
    pairs = pair_arms(list(arms))
    agreed = check_same([b] + list(arms.values()))

    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"submission": sub.name, "agreed": agreed, "bootstrap": n_boot,
              "bootstrap_seed": seed, "pairs": [], "caveat": (
                  "One seed per arm. On our own corpus the same quantity moved 3.9 % (DUD-E) and "
                  "7.1 % (DEKOIS) between two seeds, so this interval is the spread across "
                  "targets and not across training runs.")}

    for treated, control in pairs:
        t_arm, c_arm = arms[treated], arms[control]
        benches = sorted(set(b["benchmarks"]) & set(t_arm["benchmarks"]) & set(c_arm["benchmarks"]))
        missing = (set(b["benchmarks"]) | set(t_arm["benchmarks"])) - set(benches)
        if not benches:
            raise Refused(f"{treated}: no benchmark is scored in B and in both C arms")
        entry = {"treated": treated, "control": control, "benchmarks": {},
                 "benchmarks_not_in_every_arm": sorted(missing)}
        for bench in benches:
            series = {"B": b["benchmarks"][bench][0],
                      treated: t_arm["benchmarks"][bench][0],
                      control: c_arm["benchmarks"][bench][0]}
            targets = common_targets(series, bench)
            per_metric = {}
            rows = []
            for m in METRICS:
                dt, dc, used = [], [], []
                for tid in targets:
                    vb, vt, vc = (series["B"][tid][m], series[treated][tid][m],
                                  series[control][tid][m])
                    if None in (vb, vt, vc):
                        continue
                    dt.append(vb - vt)
                    dc.append(vb - vc)
                    used.append(tid)
                if not dt:
                    continue
                n = len(dt)
                mt, mc = sum(dt) / n, sum(dc) / n
                per_metric[m] = {"n_targets": n, "drop_treated": mt, "drop_control": mc,
                                 "lambda": mt - mc, **bootstrap(dt, dc, n_boot, seed)}
                if m == METRICS[0]:
                    rows = used
            entry["benchmarks"][bench] = {"n_targets": len(targets), "metrics": per_metric}

            csv_path = out_dir / f"per_target_{treated}_{bench.replace('/', '_')}.csv"
            with open(csv_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["target_id"] + [f"{p}_{m}" for m in METRICS
                                            for p in ("B", "treated", "control",
                                                      "drop_treated", "drop_control", "lambda")])
                for tid in targets:
                    row = [tid]
                    for m in METRICS:
                        vb, vt, vc = (series["B"][tid][m], series[treated][tid][m],
                                      series[control][tid][m])
                        dt = None if None in (vb, vt) else vb - vt
                        dc = None if None in (vb, vc) else vb - vc
                        lam = None if None in (dt, dc) else dt - dc
                        row += [vb, vt, vc, dt, dc, lam]
                    w.writerow(row)
            entry["benchmarks"][bench]["per_target_csv"] = csv_path.name
        report["pairs"].append(entry)

    (out_dir / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def print_report(rep: dict) -> None:
    print(f"submission: {rep['submission']}")
    for k, v in rep["agreed"].items():
        print(f"  {k:28s} {v}")
    for pair in rep["pairs"]:
        print(f"\n{pair['treated']}  vs control {pair['control']}")
        if pair["benchmarks_not_in_every_arm"]:
            print(f"  not scored in every arm, so not compared: "
                  f"{', '.join(pair['benchmarks_not_in_every_arm'])}")
        for bench, bd in pair["benchmarks"].items():
            print(f"  {bench}  ({bd['n_targets']} targets)")
            print(f"    {'metric':10s} {'drop':>10s} {'control':>10s} {'lambda':>10s}  "
                  f"{'lambda 95% CI':>24s}")
            for m, d in bd["metrics"].items():
                lo, hi = d["lambda_ci95"]
                print(f"    {m:10s} {d['drop_treated']:10.4f} {d['drop_control']:10.4f} "
                      f"{d['lambda']:10.4f}  [{lo:10.4f}, {hi:10.4f}]")
    print(f"\n{rep['caveat']}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("submission", help="e.g. submissions/05-bindclip")
    ap.add_argument("--out", default=None,
                    help="default: <submission>/comparison (outside the stage directories, so it "
                         "is never mistaken for an arm)")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0, help="the bootstrap's own seed, so the interval "
                                                        "is reproducible")
    a = ap.parse_args()
    sub = pathlib.Path(a.submission)
    out = pathlib.Path(a.out) if a.out else sub / "comparison"
    try:
        rep = compare(sub, out, a.boot, a.seed)
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 1
    print_report(rep)
    print(f"\nwrote {out}/comparison.json and the per-target tables beside it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
