"""Read-only network preparation. Never posts issues or comments."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile
import urllib.request

SUB = Path(__file__).resolve().parents[1]
CACHE = SUB / ".cache"
PACK = SUB / "runpack"


def get(url, auth=False):
    headers = {"User-Agent": "BindCLIP-runpack-preparation"}
    if auth:
        env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
        result = subprocess.run(["git", "credential", "fill"],
            input="protocol=https\nhost=github.com\n\n", text=True,
            capture_output=True, env=env, timeout=30, check=True)
        credential = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
        headers["Authorization"] = "Bearer " + credential["password"]
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as response:
        return response.read()


def main():
    CACHE.mkdir(exist_ok=True)
    (PACK / "study").mkdir(parents=True, exist_ok=True)
    api = "https://api.github.com/repos/kongwoang/Intro2DS"
    commit = json.loads(get(api + "/commits/main", auth=True))["sha"]
    names = ["RUNPACK.md", "CONTRACT.md", "report_schema.json", "assignments/05-bindclip.md",
             "tools/apply_variant.py", "scripts/validate_submission.py", "splits/MANIFEST.json"]
    variants = ["bindclip_unimol_ligandish", "bindclip_unimol_ligandish_matched"]
    names += [f"splits/specs/{v}/{v}.json.gz" for v in variants]
    for name in names:
        data = json.loads(get(api + "/contents/" + name + "?ref=" + commit, auth=True))
        target = PACK / "study" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(base64.b64decode(data["content"]))
    (PACK / "study" / "SOURCE.json").write_text(json.dumps({"repository":
        "https://github.com/kongwoang/Intro2DS", "commit": commit}, indent=2) + "\n")
    core = "ace6fae1c8479a9751f2bb1e1d6e4047427bc134"
    (CACHE / "unicore.tar.gz").write_bytes(get("https://codeload.github.com/dptech-corp/Uni-Core/tar.gz/" + core))
    for label, folder in {
        "training": "1F48zwXEtmAgwGGuKCXOMFR21U8fxEAJh",
        "benchmarks": "1zW1MGpgunynFxTKXC2Q4RgWxZmg6CInV",
        "checkpoints": "1KKID5DU_hh2e5sE5Xmem10lfSy_qWwIE",
    }.items():
        (CACHE / (label + "-drive.html")).write_bytes(get("https://drive.google.com/drive/folders/" + folder))
    release = json.loads(get("https://api.github.com/repos/mamba-org/micromamba-releases/releases/latest"))
    asset = next(a for a in release["assets"] if a["name"] == "micromamba-win-64")
    (CACHE / "micromamba.exe").write_bytes(get(asset["browser_download_url"]))
    (CACHE / "micromamba.sha256").write_text(hashlib.sha256((CACHE / "micromamba.exe").read_bytes()).hexdigest() + "\n")
    print("Study snapshot:", commit)
    print("Prepared metadata, Uni-Core source archive, and cross-platform environment solver.")


if __name__ == "__main__":
    main()
