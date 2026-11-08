"""Artifact staging and experiment commands. Imports model libraries only on the GPU host."""
import csv
import json
import math
import os
from pathlib import Path
import shutil
import sys
import urllib.request
import zipfile

from common import PACK, UPSTREAM_URL, UPSTREAM_SHA, CORE_URL, CORE_SHA, VARIANTS, COLS, sha, write_json


def clone(ctx, url, commit, destination):
    if not destination.exists():
        ctx.run(["git", "clone", "--no-checkout", url, destination])
        ctx.run(["git", "-c", "core.autocrlf=false", "checkout", "--detach", commit], cwd=destination)
    actual = ctx.run(["git", "rev-parse", "HEAD"], cwd=destination).strip()
    if actual != commit:
        raise RuntimeError(f"Wrong checkout at {destination}: {actual} != {commit}")


def setup(ctx, manager):
    import platform
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
        raise RuntimeError("Setup requires Linux x86_64. Use plan/self-test on the laptop.")
    if shutil.disk_usage(ctx.root).free < ctx.config["minimum_free_disk_gb"] * 10**9:
        raise RuntimeError("Insufficient free disk for setup, releases and checkpoints.")
    if ctx.config["unicore_cuda_extensions"]:
        raise RuntimeError("This package fixes CUDA extensions OFF; changing this requires a newly prepared package.")
    clone(ctx, UPSTREAM_URL, UPSTREAM_SHA, ctx.paths["upstream"])
    clone(ctx, CORE_URL, CORE_SHA, ctx.paths["unicore"])
    changed = ctx.run(["git", "diff", "--", "unimol/tasks/drugclip.py"], cwd=ctx.paths["upstream"])
    if not changed:
        ctx.run(["git", "apply", "--check", PACK / "changes.diff"], cwd=ctx.paths["upstream"])
        ctx.run(["git", "apply", PACK / "changes.diff"], cwd=ctx.paths["upstream"])
    ctx.verify_code()
    fresh_environment = not ctx.python.exists()
    if fresh_environment:
        ctx.run([manager, "create", "-y", "-p", ctx.paths["environment"],
            "--file", PACK / "conda-linux-64.lock"], log=ctx.out / "setup-conda.log")
    else:
        expected = {line.rsplit("#", 1)[0] for line in (PACK / "conda-linux-64.lock").read_text().splitlines()
                    if line.startswith("https://")}
        actual_text = ctx.run([manager, "list", "-p", ctx.paths["environment"], "--explicit"])
        actual = {line.rsplit("#", 1)[0] for line in actual_text.splitlines() if line.startswith("https://")}
        if expected != actual:
            raise RuntimeError("STOP: existing conda environment differs from the prepared explicit lock.")
    ctx.verify_native_environment()
    if fresh_environment or not (ctx.sub / "A1_env/requirements.txt").exists():
        tools_lock = ctx.sub / "A1_env/pip-tools.lock"
        if tools_lock.exists() and sha(tools_lock) != sha(PACK / "pip-tools.lock"):
            raise RuntimeError("STOP: A1 pip tools lock differs from the package")
        ctx.run([ctx.python, "-m", "pip", "install", "--no-deps", "--no-build-isolation",
                 "--require-hashes", "-r", tools_lock if tools_lock.exists() else PACK / "pip-tools.lock"],
                 log=ctx.out / "setup-pip-tools.log")
    ctx.run([ctx.python, "-c", "import torch; print(torch.__version__); print(torch.version.cuda)"],
        log=ctx.out / "setup-torch-import.log")
    core_log = ctx.out / "setup-unicore.log"
    has_core = ctx.run([ctx.python, "-c", "import importlib.util; print(importlib.util.find_spec('unicore') is not None)"]).strip() == "True"
    if not has_core:
        ctx.run([ctx.python, "-m", "pip", "install", "--no-deps", "--no-build-isolation", "."],
            cwd=ctx.paths["unicore"], log=core_log)
    if (ctx.sub / "A1_env/requirements.txt").exists():
        ctx.verify_environment()
    ctx.run([ctx.python, "-m", "pip", "check"], log=ctx.out / "pip-check.log")
    code = ctx.sub / "code"
    for name in ("changes.diff", "evaluation.sha256"):
        target = code / ("frozen.sha256" if name == "evaluation.sha256" else name)
        if target.exists() and sha(target) != sha(PACK / name):
            raise RuntimeError(f"STOP: refusing to replace committed code provenance: {target}")
        if not target.exists():
            shutil.copy2(PACK / name, target)
    (code / "UPSTREAM.txt").write_text(f"repository: {UPSTREAM_URL}\ncommit: {UPSTREAM_SHA}\n")


def selected_assets():
    inventory = json.loads((PACK / "release-inventory.json").read_text())
    wanted = {"train_with_hardneg_by_unimol.7z", "valid_with_hardneg_by_unimol.7z",
              "BindCLIP_hardneg.7z", "dude.zip", "pcba.zip", "train_no_test_af.zip"}
    return [a for folder in inventory.values() for a in folder if a["name"] in wanted]


def download(ctx):
    downloads = ctx.paths["downloads"]
    downloads.mkdir(parents=True, exist_ok=True)
    assets = selected_assets() + json.loads((PACK / "pretrained-assets.json").read_text())
    for asset in assets:
        destination = downloads / asset["name"]
        receipt = destination.with_suffix(destination.suffix + ".receipt.json")
        with ctx.step("download-" + asset["name"], [PACK / "release-inventory.json", PACK / "pretrained-assets.json"],
                      [destination, receipt]) as execute:
            if not execute:
                continue
            if "id" in asset:
                ctx.run([ctx.python, "-m", "gdown", "https://drive.google.com/uc?id=" + asset["id"],
                    "--continue", "-O", destination], log=ctx.out / ("download-" + asset["name"] + ".log"))
            else:
                ctx.run(["curl", "--fail", "--location", "--retry", "3", "--continue-at", "-",
                    "--output", destination, asset["url"]], log=ctx.out / ("download-" + asset["name"] + ".log"))
            if destination.stat().st_size != asset["bytes"]:
                raise RuntimeError(f"STOP: incorrect download size: {destination}")
            digest = sha(destination)
            if asset.get("sha256") and digest != asset["sha256"]:
                raise RuntimeError(f"STOP: incorrect published SHA256: {destination}")
            write_json(receipt, {**asset, "download_sha256": digest,
                "hash_kind": "published" if asset.get("sha256") else "recorded on first verified-size download"})


def extract(ctx, asset):
    archive = ctx.paths["downloads"] / asset["name"]
    destination = ctx.paths["extracted"] / Path(asset["name"]).stem
    marker = destination / "archive.sha256"
    if marker.exists():
        if marker.read_text().strip() != sha(archive):
            raise RuntimeError(f"Archive changed after extraction: {archive}")
        return destination
    destination.mkdir(parents=True, exist_ok=True)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as source:
            for item in source.infolist():
                if not (destination / item.filename).resolve().is_relative_to(destination.resolve()):
                    raise ValueError(f"Unsafe archive path: {item.filename}")
                if (item.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError("Unexpected symlink in released ZIP")
            source.extractall(destination)
    else:
        seven = ctx.python.parent / "7z"
        listing = ctx.run([seven, "l", "-slt", archive])
        # Entries begin after the separator; reject traversal before extraction.
        entries = listing.split("----------", 1)[-1]
        for line in entries.splitlines():
            if line.startswith("Path = "):
                name = line[7:]
                if not (destination / name).resolve().is_relative_to(destination.resolve()):
                    raise ValueError(f"Unsafe archive path: {name}")
        ctx.run([seven, "t", archive], log=ctx.out / ("test-" + asset["name"] + ".log"))
        ctx.run([seven, "x", "-y", "-o" + str(destination), archive], log=ctx.out / ("extract-" + asset["name"] + ".log"))
    marker.write_text(sha(archive) + "\n")
    return destination


def one(root, name):
    matches = list(Path(root).rglob(name))
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one {name} under {root}, found {matches}")
    return matches[0]


def link(source, destination):
    source, destination = Path(source).resolve(), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        if destination.resolve() != source:
            raise RuntimeError(f"Refusing to change existing data link: {destination}")
    elif destination.exists():
        if source.is_dir() or sha(source) != sha(destination):
            raise RuntimeError(f"Refusing to replace existing input: {destination}")
    else:
        destination.symlink_to(source, target_is_directory=source.is_dir())


def stage_data(ctx):
    extracted = {a["name"]: extract(ctx, a) for a in selected_assets()}
    train = one(extracted["train_with_hardneg_by_unimol.7z"], "train_with_hardneg_by_unimol.lmdb")
    valid = one(extracted["valid_with_hardneg_by_unimol.7z"], "valid_with_hardneg_by_unimol.lmdb")
    training = ctx.paths["training"]
    link(train, training / "train_with_hard_from_unimol.lmdb")
    link(valid, training / "valid_with_hard_from_unimol.lmdb")
    for name in ("dict_mol.txt", "dict_pkt.txt"):
        # Only dictionaries come from the predecessor archive; never its LMDBs.
        link(one(extracted["train_no_test_af.zip"], name), training / name)
    for archive, count, pocket_name, destination in (
        ("dude.zip", 102, "pocket.lmdb", "DUD-E/raw/all"),
        ("pcba.zip", 15, "pockets.lmdb", "lit_pcba"),
    ):
        root = extracted[archive]
        targets = [p.parent for p in root.rglob("mols.lmdb") if (p.parent / pocket_name).is_file()]
        parents = {p.parent for p in targets}
        if len(targets) != count or len(parents) != 1:
            raise RuntimeError(f"STOP: {archive} layout: expected {count} sibling targets, found {len(targets)}")
        link(next(iter(parents)), ctx.paths["upstream"] / "data" / destination)
    candidates = list(extracted["BindCLIP_hardneg.7z"].rglob("*.pt"))
    if len(candidates) != 1:
        raise RuntimeError(f"STOP: hard-negative archive contains {len(candidates)} checkpoints; select by provenance before scoring: {candidates}")
    link(candidates[0], ctx.paths["pretrained"] / "BindCLIP_hardneg.pt")
    for name in ("mol_pre_no_h_220816.pt", "pocket_pre_220816.pt"):
        link(ctx.paths["downloads"] / name, ctx.paths["pretrained"] / name)
    # Record exact LMDB bytes as additional provenance; source content check follows.
    benchmark_files = [p for archive in ("dude.zip", "pcba.zip")
                       for p in extracted[archive].rglob("*.lmdb")]
    inputs = {str(p.resolve()): sha(p) for p in [train, valid, *training.glob("dict_*.txt"),
              *benchmark_files, candidates[0], *(ctx.paths["downloads"] / n for n in
              ("mol_pre_no_h_220816.pt", "pocket_pre_220816.pt"))]}
    write_json(ctx.out / "data-files.json", inputs)


def check_source(ctx):
    source = ctx.paths["training"] / "train_with_hard_from_unimol.lmdb"
    variant = VARIANTS[0]
    spec = PACK / f"study/splits/specs/{variant}/{variant}.json.gz"
    return ctx.run([ctx.python, PACK / "study/tools/apply_variant.py", "--check-source", spec, source],
        log=ctx.out / "source-check.log")


def evaluation_command(ctx, checkpoint):
    return [ctx.python, "unimol/test.py", "--user-dir", "./unimol", ctx.paths["training"],
        "--valid-subset", "test", "--results-path", ctx.out / "upstream-test",
        "--num-workers", str(ctx.config["evaluation_workers_argument"]), "--ddp-backend", "c10d",
        "--batch-size", str(ctx.config["evaluation_batch_argument"]), "--task", "drugclip",
        "--loss", "in_batch_softmax", "--arch", "drugclip", "--fp16", "--fp16-init-scale", "4",
        "--fp16-scale-window", "256", "--seed", str(ctx.config["seed"]), "--path", checkpoint,
        "--log-interval", "100", "--log-format", "simple", "--max-pocket-atoms", "511"]


def training_command(ctx, directory, checkpoint_dir, smoke=False):
    cfg = ctx.config
    return [ctx.python.parent / "unicore-train", directory, "--user-dir", "./unimol",
        "--train-subset", "train", "--valid-subset", "valid", "--num-workers", str(cfg["num_workers_train"]),
        "--ddp-backend", "c10d", "--task", "drugclip", "--loss", "in_batch_softmax_hinge",
        "--arch", "drugclip", "--max-pocket-atoms", "256", "--optimizer", "adam",
        "--adam-betas", "(0.9, 0.999)", "--adam-eps", "1e-8", "--clip-norm", "1.0",
        "--lr-scheduler", "polynomial_decay", "--lr", "1e-3", "--warmup-ratio", "0.06",
        "--max-epoch", "1" if smoke else str(cfg["epochs"]), "--batch-size", str(cfg["batch_size"]),
        "--batch-size-valid", "64", "--fp16", "--fp16-init-scale", "4", "--fp16-scale-window", "256",
        "--update-freq", str(cfg["update_freq"]), "--seed", str(cfg["seed"]),
        "--tensorboard-logdir", checkpoint_dir / "tensorboard", "--log-interval", "100",
        "--log-format", "json", "--validate-interval", "1", "--best-checkpoint-metric", "valid_bedroc",
        "--patience", str(cfg["patience"]), "--all-gather-list-size", "2048000",
        "--save-dir", checkpoint_dir, "--tmp-save-dir", checkpoint_dir / "tmp", "--keep-last-epochs", "5",
        "--find-unused-parameters", "--maximize-best-checkpoint-metric", "--finetune-pocket-model",
        ctx.paths["pretrained"] / "pocket_pre_220816.pt", "--finetune-mol-model",
        ctx.paths["pretrained"] / "mol_pre_no_h_220816.pt"]


def aggregate(target_dir, destination, expected):
    rows = []
    for file in sorted(Path(target_dir).glob("*.csv")):
        with file.open(newline="") as handle:
            values = list(csv.DictReader(handle))
        if len(values) != 1:
            raise RuntimeError(f"Invalid target dump: {file}")
        rows.extend(values)
    ids = {row["target_id"] for row in rows}
    if ids != set(expected) or len(ids) != len(rows):
        raise RuntimeError(f"Target mismatch; missing={set(expected)-ids}; extra={ids-set(expected)}")
    for row in rows:
        if not 0 < int(row["n_actives"]) < int(row["n_total"]):
            raise RuntimeError(f"Invalid target counts: {row}")
        for key in COLS[3:]:
            if not math.isfinite(float(row[key])):
                raise RuntimeError(f"Non-finite metric: {row}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLS)
        writer.writeheader()
        writer.writerows(rows)
    return rows
