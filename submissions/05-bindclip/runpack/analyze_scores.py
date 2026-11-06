"""Offline sensitivity analysis only; official upstream metric code stays frozen."""
import argparse
import csv
from pathlib import Path
import numpy as np
from rdkit.ML.Scoring.Scoring import CalcBEDROC


def analyze(directory, output):
    rows = []
    for path in sorted(Path(directory).glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            # Exactly the same ranking operation as upstream cal_metrics.
            scores = np.concatenate((np.expand_dims(data["scores"], 1), np.expand_dims(data["labels"], 1)), axis=1)
            scores = scores[scores[:, 0].argsort()[::-1]]
            rows.append({"target_id": str(data["target_id"]),
                "bedroc_80.5": CalcBEDROC(scores, 1, 80.5), "bedroc_85": CalcBEDROC(scores, 1, 85)})
    if not rows:
        raise ValueError("No saved score arrays; cannot perform offline recomputation")
    with Path(output).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["target_id", "bedroc_80.5", "bedroc_85"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("output")
    args = parser.parse_args()
    analyze(args.directory, args.output)
