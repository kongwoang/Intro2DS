"""Independently verify archived metrics using the recorded NumPy/RDKit versions."""
import csv
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
import rdkit
from rdkit.ML.Scoring.Scoring import CalcAUC, CalcBEDROC, CalcEnrichment

SUB = Path(__file__).resolve().parents[1]
EXTRACTED = SUB / ".cache/evidence-a"
EVIDENCE = EXTRACTED / "out/submissions/05-bindclip"


def rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    assert np.__version__ == "1.24.4", np.__version__
    assert rdkit.__version__ == "2022.09.5", rdkit.__version__
    summary = json.loads((EVIDENCE / "A2_reproduce/summary.json").read_text())
    checks = []
    for result in summary["results"]:
        directory = EVIDENCE / "A2_reproduce" / Path(result["per_target_csv"]).parent
        table = rows(directory / "per_target.csv")
        offline = {r["target_id"]: r for r in rows(directory / "bedroc_alpha_comparison.csv")}
        assert len(table) == result["n_targets"]
        maxima = {key: 0.0 for key in result["metrics"]}
        alpha85 = []
        for row in table:
            name = hashlib.sha256(row["target_id"].encode()).hexdigest() + ".npz"
            with np.load(directory / "targets" / name, allow_pickle=False) as data:
                assert str(data["target_id"]) == row["target_id"]
                labels, scores = data["labels"], data["scores"]
                assert len(scores) == int(row["n_total"])
                assert int(np.sum(labels)) == int(row["n_actives"])
                assert set(np.unique(labels)).issubset({0, 1})
                ranked = np.concatenate((np.expand_dims(scores, 1), np.expand_dims(labels, 1)), axis=1)
                ranked = ranked[ranked[:, 0].argsort()[::-1]]
                values = {"auroc": CalcAUC(ranked, 1), "bedroc": CalcBEDROC(ranked, 1, 80.5)}
                values.update(zip(("ef_0.005", "ef_0.01", "ef_0.02", "ef_0.05"),
                                  CalcEnrichment(ranked, 1, [.005, .01, .02, .05])))
                for key, value in values.items():
                    error = abs(float(value) - float(row[key]))
                    maxima[key] = max(maxima[key], error)
                    assert error <= 1e-12, (row["target_id"], key, error)
                second = CalcBEDROC(ranked, 1, 85)
                alpha85.append(second)
                assert abs(second - float(offline[row["target_id"]]["bedroc_85"])) <= 1e-12
        means = {key: float(np.mean([float(row[key]) for row in table])) for key in result["metrics"]}
        for key, value in means.items():
            assert abs(value - result["metrics"][key]) <= 1e-12
        checks.append({"benchmark": result["benchmark"], "n_targets": len(table),
            "n_total": sum(int(row["n_total"]) for row in table),
            "n_actives": sum(int(row["n_actives"]) for row in table),
            "max_metric_absolute_error": maxima, "bedroc_alpha80_5": means["bedroc"],
            "bedroc_alpha85": float(np.mean(alpha85)), "auroc": means["auroc"]})
    # This audit validates code provenance without regenerating the frozen listing.
    cloud_listing = (EVIDENCE / "code/frozen.sha256").read_bytes()
    assert cloud_listing == (SUB / "runpack/evaluation.sha256").read_bytes()
    assert (EVIDENCE / "code/changes.diff").read_bytes() == (SUB / "code/changes.diff").read_bytes()
    freeze_digest = hashlib.sha256(cloud_listing).hexdigest()
    diff_digest = hashlib.sha256((EVIDENCE / "code/changes.diff").read_bytes()).hexdigest()
    for stage in ("A1_env", "A2_reproduce", "A3_smoke"):
        value = json.loads((EVIDENCE / stage / "summary.json").read_text())
        assert value["code"]["frozen_sha256_file"] == freeze_digest
        assert value["code"]["changes_diff_sha256"] == diff_digest
        assert value["run"]["seed"] == 42
    log = (EVIDENCE / "A3_smoke/log.txt").read_text()
    train_line = next(line for line in log.splitlines() if " | train | {" in line)
    train = json.loads(train_line.split(" | train | ", 1)[1])
    reload_value = json.loads((EVIDENCE / "A3_smoke/reload.txt").read_text().strip().splitlines()[-1])
    assert reload_value["checkpoint_reloaded"] is True
    cost = json.loads((EVIDENCE / "A3_smoke/cost_estimate.json").read_text())
    estimates = cost["estimates"]
    report = {"numpy": np.__version__, "rdkit": rdkit.__version__, "benchmarks": checks,
        "frozen_listing_sha256": freeze_digest, "diff_sha256": diff_digest,
        "smoke": {"groups": cost["subset"]["n_groups"], "records": cost["subset"]["n_records"],
            "total_process_seconds": cost["measured_epoch_hours"] * 3600,
            "reported_training_wall_seconds": float(train["train_train_wall"]),
            "successful_updates": int(train["train_num_updates"]),
            "nominal_updates": cost["smoke_updates_nominal"],
            "gradient_overflow_events": log.count("gradient overflow detected"),
            "reload": reload_value},
        "estimated_training_gpu_hours": estimates,
        "estimated_total_b_plus_c_gpu_hours": sum(v["hours"] for v in estimates.values())}
    path = SUB / "preflight/checkpoint-a-review.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(path.read_text())


if __name__ == "__main__":
    main()
