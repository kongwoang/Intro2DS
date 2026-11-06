"""Pin the pip distribution metadata required by torchtriton's pip check."""
import json
from pathlib import Path
import urllib.request

PACK = Path(__file__).resolve().parents[1] / "runpack"


def main():
    entries = []
    for name, version in (("cmake", "3.27.9"), ("lit", "16.0.6")):
        with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/{version}/json", timeout=60) as response:
            metadata = json.load(response)
        if name == "cmake":
            entry = next(item for item in metadata["urls"] if item["filename"].endswith(".whl")
                and "manylinux" in item["filename"] and "x86_64" in item["filename"])
        else:
            entry = next((item for item in metadata["urls"] if item["filename"].endswith("none-any.whl")),
                next(item for item in metadata["urls"] if item["packagetype"] == "sdist"))
        entries.append({"name": name, "version": version, "url": entry["url"],
            "sha256": entry["digests"]["sha256"], "bytes": entry["size"],
            "requires_dist": metadata["info"].get("requires_dist"), "filename": entry["filename"]})
    (PACK / "pip-tools.json").write_text(json.dumps(entries, indent=2) + "\n")
    (PACK / "pip-tools.lock").write_text("# Supplements to the explicit conda lock; no dependency solving at install time.\n" +
        "\n".join(f"{e['name']} @ {e['url']} --hash=sha256:{e['sha256']}" for e in entries) + "\n")
    print(json.dumps(entries, indent=2))


if __name__ == "__main__":
    main()
