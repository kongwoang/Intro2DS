"""Turn the successful cross-platform solve into an explicit Linux lock."""
import json
from pathlib import Path
from prepare_sources import get

SUB = Path(__file__).resolve().parents[1]
PACK = SUB / "runpack"


def main():
    result = json.loads((SUB / ".cache/linux-solve.json").read_text(encoding="utf-8-sig"))
    if not result.get("success"):
        raise RuntimeError("Environment solve did not succeed")
    packages = result["actions"]["LINK"]
    lines = ["# Solved on Windows for linux-64; not an executed A1 environment.", "@EXPLICIT"]
    for package in packages:
        url = package["url"]
        digest = package.get("md5")
        if not digest:
            raise RuntimeError("Missing conda artifact digest: " + url)
        lines.append(url + "#" + digest)
    (PACK / "conda-linux-64.lock").write_bytes(("\n".join(lines) + "\n").encode())
    summary = {"status": "resolved, not installed or GPU-tested", "platform": "linux-64",
        "virtual_cuda": "11.8", "virtual_glibc": "2.17", "packages": [
            {key: p.get(key) for key in ("name", "version", "build", "url", "md5", "sha256", "size")}
            for p in packages]}
    (PACK / "environment-resolution.json").write_text(json.dumps(summary, indent=2) + "\n")
    if (PACK / "bootstrap-tool.json").exists() and (PACK / "pretrained-assets.json").exists():
        print(f"Explicit lock: {len(packages)} packages; existing pinned tool/artifact metadata preserved.")
        return
    release = json.loads(get("https://api.github.com/repos/mamba-org/micromamba-releases/releases/latest"))
    asset = next(a for a in release["assets"] if a["name"] == "micromamba-linux-64")
    if not (asset.get("digest") or "").startswith("sha256:"):
        raise RuntimeError("No published digest for the Linux micromamba binary")
    (PACK / "bootstrap-tool.json").write_text(json.dumps({"version": release["tag_name"],
        "url": asset["browser_download_url"], "sha256": asset["digest"].split(":", 1)[1]}, indent=2) + "\n")
    metadata = json.loads(get("https://huggingface.co/api/models/dptech/Uni-Mol-Models?blobs=true"))
    selected = []
    for name in ("mol_pre_no_h_220816.pt", "pocket_pre_220816.pt"):
        entry = next(s for s in metadata["siblings"] if s["rfilename"] == name)
        selected.append({"name": name, "bytes": entry["size"], "sha256": entry["lfs"]["sha256"],
            "url": "https://huggingface.co/dptech/Uni-Mol-Models/resolve/" + metadata["sha"] + "/" + name,
            "source": "Official DP Technology Uni-Mol pretrained initialization weights"})
    (PACK / "pretrained-assets.json").write_text(json.dumps(selected, indent=2) + "\n")
    print(f"Explicit lock: {len(packages)} packages, {sum(p.get('size', 0) for p in packages)/1e9:.2f} GB compressed")
    print("Core packages:", {p["name"]: p["version"] for p in packages if p["name"] in
        {"python", "pytorch", "pytorch-cuda", "pyg", "pytorch-scatter", "pytorch-sparse", "pytorch-cluster", "rdkit", "numpy"}})


if __name__ == "__main__":
    main()
