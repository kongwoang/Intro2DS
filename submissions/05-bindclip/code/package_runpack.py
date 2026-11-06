"""Build a portable package; excludes machine state, local config, and downloaded artifacts."""
import hashlib
import json
from pathlib import Path
import zipfile
import argparse

SUB = Path(__file__).resolve().parents[1]
PACK = SUB / "runpack"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="bindclip-vast-runpack.zip")
    options = parser.parse_args()
    if Path(options.name).name != options.name or not options.name.endswith(".zip"):
        parser.error("--name must be a ZIP basename")
    files = [p for p in sorted(PACK.rglob("*")) if p.is_file()
        and not any(part in ("__pycache__", "out", ".cache") for part in p.relative_to(PACK).parts)
        and p.name not in ("config.local.json", "MANIFEST.sha256.json")]
    hashes = {p.relative_to(PACK).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    manifest = PACK / "MANIFEST.sha256.json"
    manifest.write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    archive = SUB / options.name
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as output:
        for path in files + [manifest]:
            output.write(path, "bindclip-runpack/" + path.relative_to(PACK).as_posix())
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    (SUB / (archive.name + ".sha256")).write_text(digest + "  " + archive.name + "\n")
    print(f"Packaged {len(files) + 1} files: {archive} ({archive.stat().st_size:,} bytes)")
    print("SHA256:", digest)


if __name__ == "__main__":
    main()
