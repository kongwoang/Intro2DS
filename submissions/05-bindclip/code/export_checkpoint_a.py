"""Export cloud evidence for review; no inference, training, issue posting or instance changes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", default="/workspace/bindclip-runpack")
    parser.add_argument("--destination", default="/workspace/bindclip-checkpoint-a-evidence.tar.gz")
    options = parser.parse_args()
    pack = Path(options.pack).resolve()
    config = json.loads((pack / "config.local.json").read_text())
    root = Path(config["work_root"])
    out = root / config["paths"]["output"]
    submission = root / config["paths"]["submission"]
    python = root / config["paths"]["environment"] / "bin/python"
    if Path(sys.executable).resolve() != python.resolve():
        raise RuntimeError("Run this exporter with the configured environment's Python")
    lock = out / "RUNNING.lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    try:
        sys.path.insert(0, str(pack))
        from verify_bundle import verify
        verify(pack)
        for stage in ("A1_env", "A2_reproduce", "A3_smoke"):
            if not (submission / stage / "summary.json").is_file():
                raise RuntimeError("Missing completed stage: " + stage)
        for name in ("a3-train", "a3-reload"):
            if not (out / "markers" / (name + ".json")).exists():
                raise RuntimeError("Missing successful smoke evidence: " + name)
        report = submission / "REPORT.md"
        text = report.read_text()
        for task in ("DUDE", "PCBA"):
            note = submission / "A2_reproduce" / ("full-" + task) / "profile-consistency-note.md"
            if note.exists() and note.read_text().strip() not in text:
                text += "\n\n## Recorded profile/full consistency review — " + task + "\n\n" + note.read_text()
        report.write_text(text)
        environment = dict(os.environ)
        environment["PYTHONUTF8"] = "1"
        result = subprocess.run([str(python), str(pack / "study/scripts/validate_submission.py"), str(submission)],
            env=environment, capture_output=True, text=True, encoding="utf-8")
        (out / "final-validation.txt").write_text(result.stdout + result.stderr)
        print(result.stdout + result.stderr)
        if result.returncode:
            raise RuntimeError("Final evidence validation failed")
        manifest = {}
        for path in sorted(out.rglob("*")):
            if path.is_file() and path.name not in ("RUNNING.lock", "export-manifest.json"):
                digest = hashlib.sha256()
                with path.open("rb") as handle:
                    for chunk in iter(lambda: handle.read(1024**2), b""):
                        digest.update(chunk)
                manifest[path.relative_to(out).as_posix()] = digest.hexdigest()
        (out / "export-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        destination = Path(options.destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(destination, "w:gz") as archive:
            archive.add(out, arcname="out", filter=lambda member: None if Path(member.name).name == "RUNNING.lock" else member)
            archive.add(pack, arcname="bindclip-runpack", filter=lambda member: None if "__pycache__" in Path(member.name).parts else member)
            for name in ("recover_a2_results.py", "diagnose_profile_mismatch.py"):
                helper = pack.parent / name
                if helper.exists():
                    archive.add(helper, arcname=name)
            archive.add(Path(__file__), arcname="export_checkpoint_a.py")
        digest = hashlib.sha256(destination.read_bytes()).hexdigest()
        destination.with_name(destination.name + ".sha256").write_text(digest + "  " + destination.name + "\n")
        estimates = json.loads((submission / "A3_smoke/cost_estimate.json").read_text())
        print(json.dumps({"measured_epoch_hours": estimates["measured_epoch_hours"],
            "estimates": estimates["estimates"], "method": estimates["method"]}, indent=2))
        print("Evidence archive:", destination)
        print("Size MiB:", round(destination.stat().st_size / 2**20, 2))
        print("SHA256:", digest)
        print("Checkpoints and LMDBs are excluded. Preserve their existing volume copies separately.")
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
