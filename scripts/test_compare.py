#!/usr/bin/env python3
"""Regression tests for compare_arms.py, on a submission small enough to compute by hand.

The arithmetic is checked against numbers worked out on paper, and every refusal is reproduced,
because the refusals are the point: a comparison that quietly drops the control arm, or quietly
compares two different target lists, is worse than no comparison.
"""
import json
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
S = ROOT / ".test_compare"
HDR = "target_id,n_actives,n_total,auroc,bedroc,ef_0.005,ef_0.01,ef_0.02,ef_0.05"


def summ(seed=1, frozen="f" * 64, diff="d" * 64, results=None):
    return {"assignee_id": "x", "model": "m",
            "run": {"seed": seed, "checkpoint_rule": "best",
                    "command_file": "code/run.sh", "wall_clock_hours": 1.0, "gpu_hours": 1.0},
            "code": {"frozen_sha256_file": frozen, "changes_diff_sha256": diff},
            "results": results or []}


def csv_for(vals):
    """vals: {target: auroc}. The other metrics are filled so only auroc is interesting."""
    lines = [HDR]
    for t, v in vals.items():
        lines.append(f"{t},10,1000,{v},0.5,1,2,3,4")
    return "\n".join(lines) + "\n"


def write(stage: pathlib.Path, vals, **kw):
    stage.mkdir(parents=True, exist_ok=True)
    (stage / "pt.csv").write_text(csv_for(vals))
    (stage / "log.txt").write_text("ran\n")
    (stage / "summary.json").write_text(json.dumps(summ(
        results=[{"benchmark": "DUD-E", "n_targets": len(vals), "per_target_csv": "pt.csv",
                  "metrics": {"auroc": sum(vals.values()) / len(vals)}}], **kw)))


def build(b, treated, control, **kw):
    shutil.rmtree(S, ignore_errors=True)
    write(S / "B_retrain_released", b)
    if treated is not None:
        write(S / "C_retrain_variants" / "v_ligandish", treated, **kw)
    if control is not None:
        write(S / "C_retrain_variants" / "v_ligandish_matched", control)


def run(*extra):
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "compare_arms.py"), str(S),
                        "--boot", "200", *extra], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


print("=" * 70, "\nCASE 1: the arithmetic\n", "=" * 70)
# B 0.90/0.80/0.70, treated 0.60/0.60/0.40, matched 0.80/0.75/0.65
#   drop_treated = (0.30 + 0.20 + 0.30)/3 = 0.2666667
#   drop_control = (0.10 + 0.05 + 0.05)/3 = 0.0666667
#   lambda       = 0.2000000
build({"t1": 0.90, "t2": 0.80, "t3": 0.70},
      {"t1": 0.60, "t2": 0.60, "t3": 0.40},
      {"t1": 0.80, "t2": 0.75, "t3": 0.65})
rc, out = run()
assert rc == 0, out
rep = json.loads((S / "comparison" / "comparison.json").read_text())
m = rep["pairs"][0]["benchmarks"]["DUD-E"]["metrics"]["auroc"]
assert abs(m["drop_treated"] - 0.2666666667) < 1e-9, m
assert abs(m["drop_control"] - 0.0666666667) < 1e-9, m
assert abs(m["lambda"] - 0.2) < 1e-9, m
assert m["n_targets"] == 3
lo, hi = m["lambda_ci95"]
assert lo <= m["lambda"] <= hi, m
print(f"-> drop {m['drop_treated']:.6f}, control {m['drop_control']:.6f}, "
      f"lambda {m['lambda']:.6f} [{lo:.4f}, {hi:.4f}]")

pt = (S / "comparison" /
      "per_target_v_ligandish_DUD-E.csv").read_text().splitlines()
assert len(pt) == 4, pt
cols = pt[0].split(",")
row = dict(zip(cols, pt[1].split(",")))
assert abs(float(row["drop_treated_auroc"]) - 0.30) < 1e-9, row
assert abs(float(row["lambda_auroc"]) - 0.20) < 1e-9, row
print("-> the per-target table carries B, both arms, both drops and lambda")

print("\n" + "=" * 70, "\nCASE 2: the control arm is not optional\n", "=" * 70)
build({"t1": 0.9}, {"t1": 0.6}, None)
rc, out = run()
assert rc == 1 and "no matched control arm" in out, out
print("-> a treated arm with no matched arm is refused")

build({"t1": 0.9}, None, {"t1": 0.8})
rc, out = run()
assert rc == 1 and "only matched arms" in out, out
print("-> and so is a submission of controls alone")

print("\n" + "=" * 70, "\nCASE 3: the arms must differ by the training file alone\n", "=" * 70)
build({"t1": 0.9, "t2": 0.8}, {"t1": 0.6, "t2": 0.6}, {"t1": 0.8, "t2": 0.75}, seed=7)
rc, out = run()
assert rc == 1 and "run.seed differs across arms" in out, out
print("-> a seed that differs between B and C is refused")

build({"t1": 0.9, "t2": 0.8}, {"t1": 0.6, "t2": 0.6}, {"t1": 0.8, "t2": 0.75}, diff="e" * 64)
rc, out = run()
assert rc == 1 and "code.changes_diff_sha256 differs" in out, out
print("-> so is a diff that differs")

print("\n" + "=" * 70, "\nCASE 4: the same targets in every arm\n", "=" * 70)
build({"t1": 0.9, "t2": 0.8}, {"t1": 0.6}, {"t1": 0.8, "t2": 0.75})
rc, out = run()
assert rc == 1 and "does not score the same targets" in out, out
print("-> a short arm is refused, with the missing targets named")

print("\n" + "=" * 70, "\nCASE 5: missing pieces\n", "=" * 70)
build({"t1": 0.9}, {"t1": 0.6}, {"t1": 0.8})
(S / "C_retrain_variants" / "v_ligandish" / "pt.csv").unlink()
rc, out = run()
assert rc == 1 and "is missing" in out, out
print("-> a results entry pointing at no file is refused")

build({"t1": 0.9}, {"t1": 0.6}, {"t1": 0.8})
shutil.rmtree(S / "B_retrain_released")
rc, out = run()
assert rc == 1 and "B_retrain_released" in out, out
print("-> and so is a C with no B to compare against")

print("\n" + "=" * 70, "\nCASE 6: the interval is reproducible\n", "=" * 70)
# The per-target drops have to vary, or the bootstrap is degenerate: with the same drop on every
# target every resample has the same mean, the interval is a point, and the seed cannot move it.
build({f"t{i}": 0.90 - i * 0.01 for i in range(20)},
      {f"t{i}": 0.90 - i * 0.01 - (0.10 + (i % 4) * 0.06) for i in range(20)},
      {f"t{i}": 0.90 - i * 0.01 - (0.04 + (i % 3) * 0.02) for i in range(20)})
def ci_for(seed):
    rc, out = run("--seed", seed)
    assert rc == 0, out
    rep = json.loads((S / "comparison" / "comparison.json").read_text())
    assert rep["bootstrap_seed"] == int(seed), rep["bootstrap_seed"]
    return rep["pairs"][0]["benchmarks"]["DUD-E"]["metrics"]["auroc"]["lambda_ci95"]


first, second, third = ci_for("3"), ci_for("3"), ci_for("4")
assert first == second, (first, second)
assert first != third, (first, third)
print("-> same bootstrap seed, same interval; a different seed moves it")

shutil.rmtree(S, ignore_errors=True)
print("\nALL COMPARISON TESTS PASS")
