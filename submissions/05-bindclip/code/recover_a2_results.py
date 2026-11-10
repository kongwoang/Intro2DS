"""Validate already-computed results after a profile-roundoff check; no inference or metric edits."""
import argparse
from collections import Counter
import csv
import hashlib
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import pickle
import re
import sys
import time

import numpy as np


def require(condition, message):
    if not condition:
        raise RuntimeError("STOP: " + message)


def compare(profile, full, old_scores, new_scores, old_labels, new_labels):
    require(old_scores.dtype == new_scores.dtype == np.float16, "expected saved FP16 score arrays")
    require(old_scores.shape == new_scores.shape and np.array_equal(old_labels, new_labels), "labels or score shapes differ")
    require(np.isfinite(old_scores).all() and np.isfinite(new_scores).all(), "non-finite scores")
    require(np.max(np.abs(old_scores)) <= 1.01 and np.max(np.abs(new_scores)) <= 1.01, "scores outside cosine-similarity range")
    for key in ("target_id", "n_actives", "n_total", "ef_0.005", "ef_0.01", "ef_0.02", "ef_0.05"):
        require(profile[key] == full[key], "profile/full mismatch in " + key)
    count = max(1, int(np.ceil(len(old_scores) * .01)))
    require(set(np.argsort(old_scores)[-count:]) == set(np.argsort(new_scores)[-count:]), "top-1% membership changed")
    delta = new_scores.astype(np.float64) - old_scores.astype(np.float64)
    # Use the representation's fixed unit-scale precision, not a metric tolerance
    # chosen to pass the paper's gate. Official metric values remain untouched.
    limit = float(np.finfo(np.float16).eps)
    require(float(np.max(np.abs(delta))) <= limit, "score changes exceed unit-scale FP16 epsilon")
    return {"max_abs_score_delta": float(np.max(np.abs(delta))), "unit_scale_fp16_epsilon": limit,
        "mean_abs_score_delta": float(np.mean(np.abs(delta))), "top_1pct_size": count,
        "all_four_efs_identical": True, "labels_identical": True,
        "metric_deltas": {key: float(full[key]) - float(profile[key]) for key in ("auroc", "bedroc")}}


def verify_no_sampling_variation(target_dir, pocket_name):
    import lmdb
    molecule_forms = Counter()
    with lmdb.open(str(target_dir / "mols.lmdb"), subdir=False, readonly=True, lock=False) as database:
        with database.begin() as transaction:
            for key, payload in transaction.cursor():
                item = pickle.loads(payload)
                coordinates = np.asarray(item["coordinates"])
                single = coordinates.ndim == 3 and coordinates.shape[0] == 1 and coordinates.shape[-1] == 3
                direct = coordinates.ndim == 2 and coordinates.shape[-1] == 3
                require(single or direct, f"multiple/unsupported molecule conformers at key {key!r}; random seed can change inputs")
                molecule_forms["one_conformer" if single else "direct_coordinates"] += 1
    pocket_sizes = []
    with lmdb.open(str(target_dir / pocket_name), subdir=False, readonly=True, lock=False) as database:
        with database.begin() as transaction:
            for key, payload in transaction.cursor():
                item = pickle.loads(payload)
                mapped = [atom[1] if atom[0].isdigit() else atom[0] for atom in item["pocket_atoms"]]
                size = sum(atom != "H" for atom in mapped)
                require(size <= 511, f"pocket {key!r} requires random cropping; seed instability can affect inputs")
                pocket_sizes.append(size)
    return {"molecule_coordinate_forms": dict(molecule_forms), "pocket_non_hydrogen_atom_counts": pocket_sizes,
        "none_epoch_seed_cannot_change_conformer_or_crop_for_this_target": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", default="/workspace/bindclip-runpack")
    parser.add_argument("--task", choices=("DUDE", "PCBA"), default="DUDE")
    options = parser.parse_args()
    sys.path.insert(0, options.pack)
    from common import Context, PACK, COLS, sha, write_json
    from operations import aggregate
    from analyze_scores import analyze
    from verify_bundle import verify
    verify(PACK)
    ctx = Context(PACK / "config.local.json")
    require(Path(sys.executable).resolve() == ctx.python.resolve(), "run this diagnostic using the configured environment's Python")
    lock = ctx.out / "RUNNING.lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    started = time.monotonic()
    try:
        ctx.verify_environment()
        ctx.verify_code()
        ctx.verify_data()
        task = options.task
        benchmark = "DUD-E" if task == "DUDE" else "LIT-PCBA"
        count = 102 if task == "DUDE" else 15
        targets_root = ctx.paths["upstream"] / ("data/DUD-E/raw/all" if task == "DUDE" else "data/lit_pcba")
        stage = ctx.sub / "A2_reproduce"
        directory = stage / ("full-" + task)
        profile_dir = stage / ("profile-" + task)
        checkpoint = ctx.paths["pretrained"] / "BindCLIP_hardneg.pt"
        inputs = [checkpoint, PACK / "evaluation.sha256", ctx.out / "data-files.json", ctx.sub / "A1_env/requirements.txt"]
        profile_marker = json.loads((ctx.out / "markers" / ("a2-profile-" + task + ".json")).read_text())
        require(profile_marker["signature"] == ctx.signature(inputs), "profile input provenance no longer matches")
        require(all(sha(path) == digest for path, digest in profile_marker["outputs"].items()), "profile outputs changed")
        marker = ctx.out / "markers" / ("a2-full-" + task + ".json")
        if marker.exists():
            previous = json.loads(marker.read_text())
            require(previous["signature"] == ctx.signature(inputs), "completed input provenance changed")
            require(all(sha(path) == digest for path, digest in previous["outputs"].items()), "completed outputs changed")
            print("Existing completed result verified; no changes made.")
            return
        history = json.loads((ctx.out / "timings.json").read_text())
        failure = next(row for row in reversed(history) if row["step"] == "a2-full-" + task)
        require(failure["status"] == "failed" and failure.get("error") == "Re-scored profile target changed; inspect before accepting results",
                "this recovery only handles the completed-inference profile-comparison failure")
        targets = [path for path in targets_root.iterdir() if path.is_dir()]
        require(len(targets) == count, "unexpected target set")
        expected = [benchmark + "/" + path.name for path in targets]
        recovery_dir = directory / "recovery"
        recovery_dir.mkdir(exist_ok=True)
        rows = aggregate(directory / "targets", recovery_dir / "verified_per_target.csv", expected)
        with (directory / "per_target.csv").open(newline="") as handle:
            existing_rows = list(csv.DictReader(handle))
        require(sorted(rows, key=lambda r: r["target_id"]) == sorted(existing_rows, key=lambda r: r["target_id"]), "saved full CSV differs from target dumps")
        offline = {row["target_id"]: row for row in analyze(directory / "targets", recovery_dir / "verified_alpha_comparison.csv")}
        require(set(offline) == set(expected), "saved score-array target set differs")
        for row in rows:
            require(abs(float(row["bedroc"]) - offline[row["target_id"]]["bedroc_80.5"]) <= 1e-12,
                    "saved metric disagrees with offline BEDROC80.5")
        text = (directory / "log.txt").read_text()
        pairs = [("auroc", "auc mean"), ("bedroc", "bedroc mean")]
        pairs += [("ef_" + ratio, "ef " + ratio + " mean") for ratio in ("0.005", "0.01", "0.02", "0.05")]
        for key, prefix in pairs:
            match = re.search(re.escape(prefix) + r"\s+([0-9.eE+-]+)", text)
            require(match is not None, "inference did not print final macro " + key)
            require(abs(float(match.group(1)) - float(np.mean([float(row[key]) for row in rows]))) <= 1e-12,
                    "upstream macro disagrees with saved target metrics: " + key)
        with (profile_dir / "per_target.csv").open(newline="") as handle:
            profile = next(csv.DictReader(handle))
        full = next(row for row in rows if row["target_id"] == profile["target_id"])
        target = profile["target_id"].split("/", 1)[1]
        geometry = verify_no_sampling_variation(targets_root / target, "pocket.lmdb" if task == "DUDE" else "pockets.lmdb")
        file = hashlib.sha256(profile["target_id"].encode()).hexdigest() + ".npz"
        with np.load(profile_dir / "targets" / file, allow_pickle=False) as left, np.load(directory / "targets" / file, allow_pickle=False) as right:
            comparison = compare(profile, full, left["scores"], right["scores"], left["labels"], right["labels"])
        receipt = {"recovery_type": "post-processing only; preserve existing full-run numbers",
            "target_id": profile["target_id"], "geometry": geometry, "comparison": comparison,
            "interpretation": "FP16-level cross-process variation with invariant sampled geometry; internal numerical cause not established",
            "official_metrics_modified": False, "evaluation_code_modified": False,
            "macro_metrics": {key: float(np.mean([float(row[key]) for row in rows])) for key in COLS[3:]},
            "original_failed_step": failure, "recovery_script_sha256": sha(__file__),
            "checkpoint_sha256": sha(checkpoint), "evaluated_targets": count,
            "profile_scores_sha256": sha(profile_dir / "targets" / file), "full_target_scores_sha256": sha(directory / "targets" / file)}
        receipt_path = directory / "profile-consistency-recovery.json"
        write_json(receipt_path, receipt)
        note = (f"Profile/full consistency review for {profile['target_id']}: all source files, checkpoint, environment and frozen code verified unchanged. "
                f"Complete target geometry scan found no random conformer/crop choice. All EFs and top-1% membership match; maximum saved-score difference {comparison['max_abs_score_delta']} "
                f"is within FP16 unit-scale epsilon {comparison['unit_scale_fp16_epsilon']}. AUROC/BEDROC differ by {comparison['metric_deltas']}. "
                "The existing full-run metrics were retained without rounding or recomputation changes. The original exact comparison failure and its GPU cost are preserved. "
                "The internal numerical cause is undetermined; the separate None-epoch seeding defect was not triggered for this target. Include this finding in REPORT.md.\n")
        (directory / "profile-consistency-note.md").write_text(note)
        outputs = [directory / "per_target.csv", directory / "bedroc_alpha_comparison.csv", directory / "log.txt", receipt_path,
                   directory / "profile-consistency-note.md"]
        write_json(marker, {"signature": ctx.signature(inputs), "outputs": {str(path): sha(path) for path in outputs},
            "postprocessing_recovery_receipt": str(receipt_path)})
        history.append({"step": "a2-postprocess-recovery-" + task, "started_utc": datetime.now(timezone.utc).isoformat(),
            "gpu_index": ctx.config["gpu_index"], "nvidia_smi_before": "CPU-only post-processing",
            "nvidia_smi_after": "CPU-only post-processing", "gpu_work": False, "status": "complete",
            "wall_clock_hours": (time.monotonic() - started) / 3600, "gpu_hours": 0})
        write_json(ctx.out / "timings.json", history)
        print(json.dumps(receipt, indent=2))
        print("Recovered and verified existing full-run output; no GPU inference rerun. Receipt:", receipt_path)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
