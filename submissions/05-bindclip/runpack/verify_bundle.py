import hashlib
import json
from pathlib import Path


def verify(directory):
    directory = Path(directory).resolve()
    manifest = json.loads((directory / "MANIFEST.sha256.json").read_text())
    for name, expected in manifest.items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory) or not path.is_file():
            raise RuntimeError(f"Missing or unsafe bundle member: {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Bundle was edited after packaging: {name}")
    print(f"Bundle manifest verified: {len(manifest)} files")


if __name__ == "__main__":
    verify(Path(__file__).resolve().parent)
