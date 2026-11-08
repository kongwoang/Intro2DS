"""Read-only CPU diagnostics for saved profile/full scores. Does not rerun evaluation."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


def read_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="/workspace/bindclip-runpack/config.local.json")
    options = parser.parse_args()
    config = json.loads(Path(options.config).read_text())
    root = Path(config["work_root"])
    paths = {key: root / value for key, value in config["paths"].items()}
    stage = paths["submission"] / "A2_reproduce"
    profile = read_rows(stage / "profile-DUDE/per_target.csv")[0]
    full_rows = read_rows(stage / "full-DUDE/per_target.csv")
    full = next(row for row in full_rows if row["target_id"] == profile["target_id"])
    result = {"status": "diagnostic only; does not accept results or change any code",
        "target_id": profile["target_id"], "full_dude_rows": len(full_rows),
        "metrics": {key: {"profile": profile[key], "full": full[key],
            "delta": float(full[key]) - float(profile[key])} for key in profile if key != "target_id"},
        "full_dude_macro_from_saved_rows": {key: float(np.mean([float(row[key]) for row in full_rows]))
            for key in ("auroc", "bedroc", "ef_0.005", "ef_0.01", "ef_0.02", "ef_0.05")}}
    name = hashlib.sha256(profile["target_id"].encode()).hexdigest() + ".npz"
    with np.load(stage / "profile-DUDE/targets" / name, allow_pickle=False) as left, \
         np.load(stage / "full-DUDE/targets" / name, allow_pickle=False) as right:
        result["array_shapes"] = {"profile_scores": list(left["scores"].shape), "full_scores": list(right["scores"].shape)}
        result["labels_identical"] = bool(np.array_equal(left["labels"], right["labels"]))
        if left["scores"].shape == right["scores"].shape:
            old, new = left["scores"], right["scores"]
            delta = new.astype(np.float64) - old.astype(np.float64)
            count = max(1, int(np.ceil(len(old) * .01)))
            result["score_comparison"] = {"bitwise_identical": bool(np.array_equal(old, new)),
                "n_changed": int(np.count_nonzero(delta)), "max_abs_delta": float(np.max(np.abs(delta))),
                "mean_abs_delta": float(np.mean(np.abs(delta))), "top_1pct_size": count,
                "top_1pct_common": len(set(np.argsort(old)[-count:]) & set(np.argsort(new)[-count:]))}
    # The released sampler hashes (seed, epoch, index), and inference leaves epoch=None.
    # Check the hash in independent interpreters with the same PYTHONHASHSEED.
    probe = """import json, numpy as np
seed_none = int(hash((42, None, 0)) % 1e6)
seed_one = int(hash((42, 1, 0)) % 1e6)
print(json.dumps({'hash_none':hash(None), 'derived_seed_epoch_none':seed_none,
 'derived_seed_epoch_1':seed_one, 'draw_epoch_none':np.random.RandomState(seed_none).randint(1000000)}))
"""
    environment = dict(os.environ, PYTHONHASHSEED=str(config["seed"]))
    result["independent_process_seed_probes"] = [json.loads(subprocess.check_output(
        [sys.executable, "-c", probe], env=environment, text=True)) for _ in range(3)]
    import lmdb
    import pickle
    target = profile["target_id"].split("/", 1)[1]
    target_dir = paths["upstream"] / "data/DUD-E/raw/all" / target
    pocket_counts = []
    with lmdb.open(str(target_dir / "pocket.lmdb"), subdir=False, readonly=True, lock=False) as database:
        with database.begin() as transaction:
            for key, payload in transaction.cursor():
                item = pickle.loads(payload)
                mapped = [atom[1] if atom[0].isdigit() else atom[0] for atom in item["pocket_atoms"]]
                pocket_counts.append({"key": key.decode(), "non_hydrogen_atoms": sum(atom != "H" for atom in mapped)})
    result["pocket_atom_counts"] = pocket_counts
    molecule_examples = []
    with lmdb.open(str(target_dir / "mols.lmdb"), subdir=False, readonly=True, lock=False) as database:
        with database.begin() as transaction:
            for index, (key, payload) in enumerate(transaction.cursor()):
                if index == 10:
                    break
                item = pickle.loads(payload)
                molecule_examples.append({"key": key.decode(), "coordinate_shape": list(np.asarray(item["coordinates"]).shape)})
    result["first_ten_molecule_coordinate_shapes"] = molecule_examples
    path = paths["output"] / "profile-mismatch-diagnostics.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print("Saved diagnostics:", path)


if __name__ == "__main__":
    main()
