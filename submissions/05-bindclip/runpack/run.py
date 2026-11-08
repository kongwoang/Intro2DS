#!/usr/bin/env python3
"""Explicit, resumable stages for BindCLIP. Never rents GPUs or posts to GitHub."""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
import urllib.request

from common import Context, PACK, VARIANTS, COLS, sha, write_json
from operations import (setup, download, stage_data, check_source, link, aggregate,
                        evaluation_command, training_command)


def a1(ctx):
    destination = ctx.sub / "A1_env"
    destination.mkdir(parents=True, exist_ok=True)
    with ctx.step("a1-import-and-source", [PACK / "evaluation.sha256", ctx.out / "data-files.json"],
                  [destination / "requirements.txt", ctx.out / "environment.json", destination / "source-check.log"], gpu=True) as execute:
        if execute:
            output = ctx.run([ctx.python, PACK / "gpu_probe.py"], cwd=ctx.paths["upstream"],
                log=destination / "import_test.txt", env={"PYTHONPATH": str(ctx.paths["upstream"])})
            metadata = json.loads(output.strip().splitlines()[-1])
            if metadata.pop("memory_gib") < ctx.config["minimum_gpu_memory_gib"]:
                raise RuntimeError("GPU memory below the configured threshold. Reassess before spending compute.")
            metadata["lockfile"] = "A1_env/requirements.txt"
            metadata["notes"] = "Uni-Core " + __import__("common").CORE_SHA + "; CUDA extensions OFF. Linux explicit conda lock also captured."
            write_json(ctx.out / "environment.json", metadata)
            (destination / "nvidia-smi.txt").write_text(ctx.smi())
            freeze = ctx.run([ctx.python, "-m", "pip", "freeze", "--all"])
            baseline = destination / "requirements.txt"
            if baseline.exists() and baseline.read_text() != freeze:
                raise RuntimeError("STOP: refusing to regenerate a different A1 lockfile")
            baseline.write_text(freeze)
            shutil.copy2(PACK / "conda-linux-64.lock", destination / "conda-linux-64.lock")
            shutil.copy2(PACK / "pip-tools.lock", destination / "pip-tools.lock")
            source_log = check_source(ctx)
            (destination / "source-check.log").write_text(source_log)
    summary = ctx.base_summary("A1_env", ["setup", "download-", "prepare-data", "a1-"])
    summary["environment"]["source_digest_ok"] = json.loads(__import__("gzip").decompress(
        (PACK / f"study/splits/specs/{VARIANTS[0]}/{VARIANTS[0]}.json.gz").read_bytes()))["source"]["content_digest"]
    write_json(destination / "summary.json", summary)


def target_layout(ctx, task):
    if task == "DUDE":
        return "DUD-E", ctx.paths["upstream"] / "data/DUD-E/raw/all", "DUD-E/raw/all", 102
    return "LIT-PCBA", ctx.paths["upstream"] / "data/lit_pcba", "lit_pcba", 15


def score(ctx, stage, checkpoint, profile=False):
    from analyze_scores import analyze
    import lmdb
    import numpy as np
    ctx.verify_environment()
    ctx.verify_code()
    ctx.verify_data()
    directory = ctx.sub / stage
    directory.mkdir(parents=True, exist_ok=True)
    result_entries = []
    profile_entries = []
    for task in ("DUDE", "PCBA"):
        benchmark, targets_root, relative_data, count = target_layout(ctx, task)
        targets = [p for p in targets_root.iterdir() if p.is_dir()]
        if len(targets) != count:
            raise RuntimeError(f"Expected {count} targets in {targets_root}, got {len(targets)}")
        counts = {}
        for target in targets:
            with lmdb.open(str(target / "mols.lmdb"), subdir=False, readonly=True, lock=False) as db:
                counts[target.name] = db.stat()["entries"]
        expected = [benchmark + "/" + target.name for target in targets]
        cwd = ctx.paths["upstream"]
        phase = "profile" if profile else "full"
        if profile:
            selected = sorted(targets, key=lambda p: p.name)[0]
            cwd = ctx.root / "profile-views" / task
            link(ctx.paths["upstream"] / "unimol", cwd / "unimol")
            link(selected, cwd / "data" / relative_data / selected.name)
            expected = [benchmark + "/" + selected.name]
        output = directory / (phase + "-" + task)
        output.mkdir(parents=True, exist_ok=True)
        target_dir = output / "targets"
        log = output / "log.txt"
        csv_path = output / "per_target.csv"
        offline_path = output / "bedroc_alpha_comparison.csv"
        name = "a2-" + phase + "-" + task if stage == "A2_reproduce" else stage.replace("/", "-") + "-score-" + task
        with ctx.step(name, [checkpoint, PACK / "evaluation.sha256", ctx.out / "data-files.json",
                            ctx.sub / "A1_env/requirements.txt"], [csv_path, offline_path, log], gpu=True) as execute:
            if execute:
                prior = json.loads((ctx.out / "timings.json").read_text())
                spent = sum(row["gpu_hours"] for row in prior if row["step"].startswith("a2-"))
                remaining = ctx.config["max_a2_gpu_hours"] - spent if stage == "A2_reproduce" else None
                if remaining is not None and remaining <= 0:
                    raise RuntimeError("A2 GPU-hour cap reached; inspect logs before another scoring attempt")
                ctx.run(evaluation_command(ctx, checkpoint) + ["--test-task", task], cwd=cwd, log=log,
                    env={"BINDCLIP_TARGET_DIR": str(target_dir)}, timeout=remaining * 3600 if remaining else None)
                rows = aggregate(target_dir, csv_path, expected)
                offline_rows = analyze(target_dir, offline_path)
                for row, other in zip(sorted(rows, key=lambda r: r["target_id"]), sorted(offline_rows, key=lambda r: r["target_id"])):
                    if row["target_id"] != other["target_id"] or not np.isclose(float(row["bedroc"]), other["bedroc_80.5"], rtol=0, atol=1e-12):
                        raise RuntimeError("Offline 80.5 recomputation disagrees with upstream output")
                if not profile:
                    profile_csv = directory / ("profile-" + task) / "per_target.csv"
                    if profile_csv.exists():
                        old = next(csv.DictReader(profile_csv.open()))
                        new = next(row for row in rows if row["target_id"] == old["target_id"])
                        if any(not math.isclose(float(old[key]), float(new[key]), abs_tol=1e-10, rel_tol=0) for key in COLS[3:]):
                            raise RuntimeError("Re-scored profile target changed; inspect before accepting results")
                    text = log.read_text()
                    pairs = [("auroc", "auc mean"), ("bedroc", "bedroc mean")]
                    pairs += [("ef_" + ratio, "ef " + ratio + " mean") for ratio in ("0.005", "0.01", "0.02", "0.05")]
                    for column, prefix in pairs:
                        match = re.search(re.escape(prefix) + r"\s+([0-9.eE+-]+)", text)
                        mean = np.mean([float(row[column]) for row in rows])
                        if not match or not np.isclose(float(match.group(1)), mean, rtol=0, atol=1e-12):
                            raise RuntimeError(f"Macro {column} dump disagrees with upstream log")
        with csv_path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        if profile:
            timings = json.loads((ctx.out / "timings.json").read_text())
            timing = next(row for row in reversed(timings) if row["step"] == name and row["status"] == "complete")
            profile_entries.append({"benchmark": benchmark, "target": rows[0]["target_id"],
                "n_profile": int(rows[0]["n_total"]), "n_benchmark": sum(counts.values()),
                "measured_hours": timing["wall_clock_hours"],
                "projected_hours_including_scaled_startup": timing["wall_clock_hours"] * sum(counts.values()) / int(rows[0]["n_total"])})
        else:
            metrics = {key: float(np.mean([float(row[key]) for row in rows])) for key in COLS[3:]}
            entry = {"benchmark": benchmark, "n_targets": count, "per_target_csv": f"full-{task}/per_target.csv",
                     "bedroc_alpha": 80.5, "metrics": metrics}
            if stage == "A2_reproduce":
                reference = 0.8014 if task == "DUDE" else 0.5915
                entry["published_reference"] = {"metric": "auroc", "value": reference,
                    "source": f"arXiv:2602.15236v1 (2026-02-16), Table {2 if task == 'DUDE' else 1}; AUROC is first metric. BEDROC not gated: paper 85 vs code 80.5. ACM text inaccessible.",
                    "gate": task == "DUDE", "relative_gap_pct": (metrics["auroc"] - reference) / reference * 100}
            result_entries.append(entry)
    if profile:
        write_json(directory / "profile-estimate.json", profile_entries)
        projected = sum(row["projected_hours_including_scaled_startup"] + row["measured_hours"] for row in profile_entries)
        if projected > ctx.config["max_a2_gpu_hours"]:
            raise RuntimeError(f"STOP before full evaluation: profile projects {projected:.2f} GPU-hours, above cap")
        return
    all_rows = []
    for task in ("DUDE", "PCBA"):
        with (directory / ("full-" + task) / "per_target.csv").open(newline="") as handle:
            all_rows.extend(csv.DictReader(handle))
    with (directory / "per_target.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLS)
        writer.writeheader()
        writer.writerows(all_rows)
    (directory / "log.txt").write_text("\n".join((directory / ("full-" + t) / "log.txt").read_text() for t in ("DUDE", "PCBA")))
    summary = ctx.base_summary(stage.split("/")[0], ["a2-"] if stage == "A2_reproduce" else [stage.replace("/", "-")])
    summary["run"]["checkpoint_sha256"] = sha(checkpoint)
    summary["results"] = result_entries
    write_json(directory / "summary.json", summary)
    if stage == "A2_reproduce" and abs(result_entries[0]["published_reference"]["relative_gap_pct"]) > 10:
        raise RuntimeError("STOP: DUD-E AUROC is outside the 10% gate. No A3; report evidence to user. No automatic issue posting.")


def subset(ctx):
    import lmdb
    import pickle
    source = ctx.paths["training"] / "train_with_hard_from_unimol.lmdb"
    directory = ctx.root / "data/smoke"
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / "train_with_hard_from_unimol.lmdb"
    manifest = directory / "subset.json"
    if manifest.exists():
        value = json.loads(manifest.read_text())
        if value["source_sha256"] != sha(source) or value["groups_requested"] != ctx.config["smoke_groups"] or value["subset_sha256"] != sha(destination):
            raise RuntimeError("Smoke subset provenance changed")
        return directory, value
    if destination.exists():
        raise RuntimeError("Partial smoke LMDB exists without provenance; inspect it before retrying")
    groups = set()
    records = []
    with lmdb.open(str(source), subdir=False, readonly=True, lock=False) as db:
        with db.begin() as transaction:
            for key, payload in transaction.cursor():
                item = pickle.loads(payload)
                identity = (str(item["smi"]), str(item["pocket"]))
                if identity in groups or len(groups) < ctx.config["smoke_groups"]:
                    groups.add(identity)
                    records.append((key.decode(), bytes(payload)))
    with lmdb.open(str(destination), subdir=False, map_size=1 << 40) as db:
        with db.begin(write=True) as transaction:
            for i, (_, payload) in enumerate(records):
                transaction.put(str(i).encode(), payload)
        db.sync()
    for name in ("dict_mol.txt", "dict_pkt.txt", "valid_with_hard_from_unimol.lmdb"):
        link(ctx.paths["training"] / name, directory / name)
    value = {"selection": "first N distinct (smi,pocket) groups in released LMDB cursor order; preserve all raw records in selected groups",
        "groups_requested": ctx.config["smoke_groups"], "n_groups": len(groups), "n_records": len(records),
        "original_keys": [key for key, _ in records], "source_sha256": sha(source), "subset_sha256": sha(destination)}
    write_json(manifest, value)
    return directory, value


def assert_gate(ctx):
    summary = json.loads((ctx.sub / "A2_reproduce/summary.json").read_text())
    gated = [r["published_reference"] for r in summary["results"] if r["published_reference"].get("gate")]
    if len(gated) != 1 or abs(gated[0]["relative_gap_pct"]) > 10:
        raise RuntimeError("STOP: A2 gate has not passed")


def smoke(ctx):
    ctx.verify_environment()
    ctx.verify_code()
    ctx.verify_data()
    assert_gate(ctx)
    directory, subset_info = subset(ctx)
    destination = ctx.sub / "A3_smoke"
    destination.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = ctx.paths["checkpoints"] / "A3_smoke"
    checkpoint = checkpoint_dir / "checkpoint_last.pt"
    with ctx.step("a3-train", [directory / "subset.json", PACK / "evaluation.sha256",
                  ctx.sub / "A1_env/requirements.txt"], [checkpoint, destination / "log.txt"], gpu=True) as execute:
        if execute:
            ctx.run(training_command(ctx, directory, checkpoint_dir, smoke=True), cwd=ctx.paths["upstream"],
                    log=destination / "log.txt")
    reload_log = destination / "reload.txt"
    with ctx.step("a3-reload", [checkpoint], [reload_log], gpu=True) as execute:
        if execute:
            ctx.run([ctx.python, PACK / "reload_checkpoint.py", checkpoint, directory],
                cwd=ctx.paths["upstream"], log=reload_log, env={"PYTHONPATH": str(ctx.paths["upstream"])})
    timings = json.loads((ctx.out / "timings.json").read_text())
    training_times = [r for r in timings if r["step"] == "a3-train"]
    if len(training_times) != 1 or training_times[0]["status"] != "complete":
        raise RuntimeError("A3 was interrupted: checkpoint reload is recorded, but repeat timing in a NEW work_root for an unbiased one-epoch estimate")
    hours = training_times[0]["wall_clock_hours"]
    source = json.loads(__import__("gzip").decompress((PACK / f"study/splits/specs/{VARIANTS[0]}/{VARIANTS[0]}.json.gz").read_bytes()))
    sizes = {"released": source["source"]["n_records"]}
    manifest = json.loads((PACK / "study/splits/MANIFEST.json").read_text())
    sizes.update({variant: manifest[variant]["files"][0]["n_records"] for variant in VARIANTS})
    smoke_updates = math.ceil(math.ceil(subset_info["n_records"] / 48) / 4)
    estimates = {key: {"n_records": count,
        "epochs": 200, "hours": hours / smoke_updates * math.ceil(math.ceil(count / 48) / 4) * 200}
        for key, count in sizes.items()}
    write_json(destination / "cost_estimate.json", {"measured_epoch_hours": hours, "smoke_updates_nominal": smoke_updates,
        "subset": subset_info, "estimates": estimates,
        "method": "One complete smoke epoch (startup + full validation + checkpoint I/O included) / nominal optimizer updates, scaled by full-arm updates and 200 epochs. Conservative planning estimate, not a benchmarked full epoch; warmup, atom lengths, partial batches and validation overhead can bias it. Inspect log and per-step GPU contention before approval."})
    summary = ctx.base_summary("A3_smoke", ["a3-"])
    summary["run"].update(epochs=1, batch_size=48, update_freq=4, checkpoint_sha256=sha(checkpoint))
    write_json(destination / "summary.json", summary)


def approval(ctx, number, required_stage):
    """Read a merged study PR; never infer approval from elapsed time or config flags."""
    if not number:
        raise RuntimeError(f"A merged {required_stage} PR number is required")
    headers = {"User-Agent": "BindCLIP-runpack-readonly"}
    if os.environ.get("GH_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["GH_TOKEN"]
    url = f"https://api.github.com/repos/kongwoang/Intro2DS/pulls/{number}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as response:
        data = json.load(response)
    if not data.get("merged_at") or data["base"]["ref"] != "main" or data["head"]["ref"] != "sub/05-bindclip":
        raise RuntimeError("Provided PR is not a merged main-bound sub/05-bindclip PR")
    file_url = data["base"]["repo"]["url"] + f"/contents/submissions/05-bindclip/{required_stage}/summary.json?ref=" + data["merge_commit_sha"]
    with urllib.request.urlopen(urllib.request.Request(file_url, headers=headers), timeout=30) as response:
        entry = json.load(response)
    import base64
    merged = json.loads(base64.b64decode(entry["content"]))
    local = json.loads((ctx.sub / required_stage / "summary.json").read_text())
    if merged != local:
        raise RuntimeError("Merged prerequisite summary differs from local evidence")
    write_json(ctx.out / f"approval-{required_stage}.json", {"pr": number, "merged_at": data["merged_at"],
        "merge_commit": data["merge_commit_sha"], "summary_sha256": sha(ctx.sub / required_stage / "summary.json")})


def retrain(ctx, variant, pr):
    ctx.verify_environment()
    ctx.verify_code()
    ctx.verify_data()
    prerequisite = "A3_smoke" if variant == "released" else "B_retrain_released"
    approval(ctx, pr, prerequisite)
    check_source(ctx)
    stage = "B_retrain_released" if variant == "released" else "C_retrain_variants/" + variant
    directory = ctx.paths["training"]
    if variant != "released":
        directory = ctx.root / "data/variants" / variant
        directory.mkdir(parents=True, exist_ok=True)
        source = ctx.paths["training"] / "train_with_hard_from_unimol.lmdb"
        spec = PACK / f"study/splits/specs/{variant}/{variant}.json.gz"
        target = directory / "train_with_hardneg_by_unimol.lmdb"
        with ctx.step("build-" + variant, [source, spec], [target]) as execute:
            if execute:
                if target.exists():
                    raise RuntimeError("Unverified partial variant exists; inspect rather than overwrite it")
                ctx.run([ctx.python, PACK / "study/tools/apply_variant.py", spec, source, target],
                    log=directory / "variant.log")
        link(target, directory / "train_with_hard_from_unimol.lmdb")
        for name in ("dict_mol.txt", "dict_pkt.txt", "valid_with_hard_from_unimol.lmdb"):
            link(ctx.paths["training"] / name, directory / name)
    destination = ctx.sub / stage
    destination.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = ctx.paths["checkpoints"] / variant
    checkpoint = checkpoint_dir / "checkpoint_best.pt"
    attempts = destination / "training-attempts.json"
    with ctx.step(stage.replace("/", "-") + "-train", [directory / "train_with_hard_from_unimol.lmdb",
        ctx.sub / "A1_env/requirements.txt", PACK / "evaluation.sha256"], [checkpoint], gpu=True) as execute:
        if execute:
            previous = json.loads(attempts.read_text()) if attempts.exists() else []
            previous.append({"started_utc": datetime.now(timezone.utc).isoformat(),
                "resumed": (checkpoint_dir / "checkpoint_last.pt").exists()})
            write_json(attempts, previous)
            ctx.run(training_command(ctx, directory, checkpoint_dir), cwd=ctx.paths["upstream"],
                log=destination / f"train-attempt-{len(previous)}.log")
    score(ctx, stage, checkpoint)
    summary_path = destination / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["run"].update(epochs=200, batch_size=48, update_freq=4)
    name = VARIANTS[0] if variant == "released" else variant
    spec = json.loads(__import__("gzip").decompress((PACK / f"study/splits/specs/{name}/{name}.json.gz").read_bytes()))
    digest = spec["source"]["content_digest"] if variant == "released" else spec["expected_output"]["content_digest"]
    summary["training_data"] = {"split_id": variant, "files": [{"path": "train_with_hardneg_by_unimol.lmdb", "content_digest": digest}]}
    write_json(summary_path, summary)
    score_log = (destination / "log.txt").read_text()
    train_logs = "\n".join(p.read_text() for p in sorted(destination.glob("train-attempt-*.log")))
    (destination / "log.txt").write_text(train_logs + "\n" + score_log)


def report(ctx):
    original = (PACK / "REPORT.preparation.md").read_text(encoding="utf-8")
    sections = [original, "\n## Executed cloud evidence\n"]
    for stage in ("A1_env", "A2_reproduce", "A3_smoke", "B_retrain_released", *("C_retrain_variants/" + v for v in VARIANTS)):
        directory = ctx.sub / stage
        if not (directory / "summary.json").exists():
            continue
        value = json.loads((directory / "summary.json").read_text())
        sections.append(f"\n### {stage}\n\nActual GPU: {value['environment']['gpu']}. Wall clock: {value['run']['wall_clock_hours']:.4f} h; GPU allocation time: {value['run']['gpu_hours']:.4f} h. Includes failed attempts recorded by the runner.\n")
        for result in value.get("results", []):
            reference = result.get("published_reference", {})
            sections.append(f"\n{result['benchmark']}: {json.dumps(result['metrics'], sort_keys=True)}. Reference/gap: {json.dumps(reference, sort_keys=True)}.\n")
            if stage == "B_retrain_released":
                released = json.loads((ctx.sub / "A2_reproduce/summary.json").read_text())
                baseline = next(r for r in released["results"] if r["benchmark"] == result["benchmark"])
                delta = result["metrics"]["auroc"] - baseline["metrics"]["auroc"]
                sections.append(f"\nRetrained minus released-checkpoint AUROC: {delta:+.6f}.\n")
        attempts = directory / "training-attempts.json"
        if attempts.exists():
            count = sum(a["resumed"] for a in json.loads(attempts.read_text()))
            sections.append(f"\nResumed sessions: {count}. Checkpoint selection: best validation BEDROC.\n")
    estimate = ctx.sub / "A3_smoke/cost_estimate.json"
    if estimate.exists():
        sections.append("\nMeasured smoke cost and per-arm extrapolations (200 epochs):\n\n```json\n" + estimate.read_text() + "```\n")
    sections.append("\nPer-target labels come directly from the processed LMDB `label` field through the upstream loader; n_actives is the sum of the arrays actually scored. No deduplication. The molecule counts for this release appear in per_target.csv. Official metrics remain alpha 80.5; offline alpha 85 CSVs are in each benchmark directory.\n")
    (ctx.sub / "REPORT.md").write_text("\n".join(sections), encoding="utf-8")


def main():
    from verify_bundle import verify
    verify(PACK)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["plan", "setup", "gpu-check", "download", "prepare-data", "a1", "profile", "a2", "smoke", "checkpoint-a", "b", "c", "validate"])
    parser.add_argument("--config", default=str(PACK / "config.local.json"))
    parser.add_argument("--manager", default="micromamba")
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--merged-pr", type=int)
    options = parser.parse_args()
    if options.stage == "plan":
        print((PACK / "PLAN.md").read_text())
        return
    ctx = Context(options.config)
    fixed = {"seed": 42, "batch_size": 48, "update_freq": 4, "epochs": 200, "patience": 2000}
    if any(ctx.config.get(key) != value for key, value in fixed.items()):
        raise RuntimeError("STOP: experiment configuration differs from the released recipe")
    if options.stage == "c" and not options.variant:
        parser.error("c requires --variant")
    lock = ctx.out / "RUNNING.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(f"STOP: {lock} exists; verify the old job has ended before removing a stale lock")
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    try:
        print("Existing evidence:", sorted(str(p.relative_to(ctx.sub)) for p in ctx.sub.glob("*/summary.json")))
        stages = ["setup", "gpu-check", "download", "prepare-data", "a1", "profile", "a2", "smoke", "validate"] if options.stage == "checkpoint-a" else [options.stage]
        for stage in stages:
            if stage == "setup":
                with ctx.step("setup", [PACK / "conda-linux-64.lock", PACK / "changes.diff"], repeat=True) as execute:
                    if execute:
                        setup(ctx, options.manager)
            elif stage == "gpu-check":
                with ctx.step("setup-gpu-check", [PACK / "evaluation.sha256"], gpu=True, repeat=True) as execute:
                    output = ctx.run([ctx.python, PACK / "gpu_probe.py"], cwd=ctx.paths["upstream"],
                        log=ctx.out / "gpu-preflight.txt", env={"PYTHONPATH": str(ctx.paths["upstream"])})
                    if json.loads(output.strip().splitlines()[-1])["memory_gib"] < ctx.config["minimum_gpu_memory_gib"]:
                        raise RuntimeError("Configured GPU memory threshold not met")
            elif stage == "download":
                download(ctx)
            elif stage == "prepare-data":
                with ctx.step("prepare-data", [PACK / "release-inventory.json"], [ctx.out / "data-files.json"] ) as execute:
                    if execute:
                        stage_data(ctx)
                        check_source(ctx)
            elif stage == "a1":
                a1(ctx)
            elif stage in ("profile", "a2"):
                score(ctx, "A2_reproduce", ctx.paths["pretrained"] / "BindCLIP_hardneg.pt", profile=stage == "profile")
            elif stage == "smoke":
                smoke(ctx)
            elif stage in ("b", "c"):
                retrain(ctx, "released" if stage == "b" else options.variant, options.merged_pr)
            elif stage == "validate":
                report(ctx)
                ctx.run([ctx.python, PACK / "study/scripts/validate_submission.py", ctx.sub],
                    log=ctx.out / "validation.txt")
        if options.stage not in ("setup", "download", "prepare-data"):
            report(ctx)
        print("Stage complete. Checkpoint A stops here; no B/C training starts automatically.")
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
