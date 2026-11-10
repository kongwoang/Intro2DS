"""Copy verified cloud stage artifacts into their assignment directories, retaining originals."""
import hashlib
from pathlib import Path
import shutil

SUB = Path(__file__).resolve().parents[1]
SOURCE = SUB / ".cache/evidence-a/out/submissions/05-bindclip"


def main():
    backup = SUB / "preflight/before-cloud-import"
    backup.mkdir(parents=True, exist_ok=True)
    for stage in ("A1_env", "A2_reproduce", "A3_smoke"):
        destination = SUB / stage
        if destination.exists():
            for source in (SOURCE / stage).rglob("*"):
                if source.is_file() and (destination / source.relative_to(SOURCE / stage)).exists():
                    assert source.read_bytes() == (destination / source.relative_to(SOURCE / stage)).read_bytes(), source
        shutil.copytree(SOURCE / stage, destination, dirs_exist_ok=True)
    for name in ("UPSTREAM.txt", "changes.diff", "run.sh", "frozen.sha256"):
        source, destination = SOURCE / "code" / name, SUB / "code" / name
        if destination.exists() and source.read_bytes() != destination.read_bytes():
            assert name != "frozen.sha256", "Never replace a different frozen evaluation listing"
            saved = backup / name
            if not saved.exists():
                shutil.copy2(destination, saved)
        shutil.copy2(source, destination)
    report_backup = backup / "REPORT.md"
    if not report_backup.exists():
        shutil.copy2(SUB / "REPORT.md", report_backup)
    print("Copied verified A1/A2/A3 and cloud code provenance without changing artifact bytes.")
    print("Frozen listing SHA256:", hashlib.sha256((SUB / "code/frozen.sha256").read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
