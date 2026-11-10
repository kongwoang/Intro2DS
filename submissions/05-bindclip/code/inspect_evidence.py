"""Safely unpack and verify the uploaded evidence; never executes archived code."""
import hashlib
import json
from pathlib import Path
import tarfile

SUB = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    archive = SUB / "bindclip-checkpoint-a-evidence.tar.gz"
    expected = archive.with_name(archive.name + ".sha256").read_text().split()[0]
    assert digest(archive) == expected, "Archive SHA256 mismatch"
    destination = SUB / ".cache/evidence-a"
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as source:
        for member in source.getmembers():
            path = (destination / member.name).resolve()
            assert path.is_relative_to(destination.resolve()), member.name
            assert member.isdir() or member.isfile(), f"Unexpected non-regular member: {member.name}"
            if member.isdir():
                path.mkdir(parents=True, exist_ok=True)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with source.extractfile(member) as input_file:
                    path.write_bytes(input_file.read())
    for directory, manifest_name in ((destination / "out", "export-manifest.json"),
                                      (destination / "bindclip-runpack", "MANIFEST.sha256.json")):
        manifest = json.loads((directory / manifest_name).read_text())
        for name, expected in manifest.items():
            path = (directory / name).resolve()
            assert path.is_relative_to(directory.resolve()), name
            assert digest(path) == expected, f"Manifest mismatch: {name}"
        print(f"Verified {len(manifest)} files: {manifest_name}")
    print("Archive SHA256:", digest(archive))
    submission = destination / "out/submissions/05-bindclip"
    for stage in ("A1_env", "A2_reproduce", "A3_smoke"):
        print("\n" + stage)
        print((submission / stage / "summary.json").read_text())
    print("\nA3 cost estimate:")
    print((submission / "A3_smoke/cost_estimate.json").read_text())


if __name__ == "__main__":
    main()
