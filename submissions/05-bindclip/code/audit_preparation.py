"""Run the available pre-rental checks and save their actual output."""
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

SUB = Path(__file__).resolve().parents[1]
PACK = SUB / "runpack"
ROOT = SUB.parents[1]


def main():
    checks = []
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(SUB / ".cache/testdeps")
    environment["BINDCLIP_TEST_ORIGINAL"] = "D:/LEARN/bindclip-upstream/unimol/tasks/drugclip.py"
    environment["BINDCLIP_TEST_PATCHED"] = str(SUB / ".cache/patched/unimol/tasks/drugclip.py")
    commands = [
        ("python-compilation", [sys.executable, "-m", "compileall", "-q", str(PACK), str(SUB / "code")]),
        ("cpu-fixtures", [sys.executable, "-X", "utf8", str(PACK / "self_test.py")]),
        ("bash-syntax", ["C:/Program Files/Git/bin/bash.exe", "-n", str(PACK / "launch.sh")]),
        ("upstream-patch-check", ["git", "-c", "safe.directory=D:/LEARN/bindclip-upstream",
            "-C", "D:/LEARN/bindclip-upstream", "apply", "--check", str(PACK / "changes.diff")]),
        ("bundle-integrity", [sys.executable, str(PACK / "verify_bundle.py")]),
        ("plan-cli", [sys.executable, str(PACK / "run.py"), "plan"]),
    ]
    for name, command in commands:
        result = subprocess.run(command, env=environment, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=90)
        (SUB / "preflight" / (name + ".txt")).write_text(result.stdout + result.stderr, encoding="utf-8")
        checks.append({"name": name, "exit_code": result.returncode})
        print(name, result.returncode)
        if result.returncode:
            print(result.stdout + result.stderr)
    with zipfile.ZipFile(SUB / "bindclip-vast-runpack.zip") as archive:
        bad = archive.testzip()
        checks.append({"name": "zip-crc", "passed": bad is None})
        assert bad is None, bad
        assert not any("config.local.json" in name or "__pycache__" in name for name in archive.namelist())
    solve = json.loads((PACK / "environment-resolution.json").read_text())
    assert solve["platform"] == "linux-64"
    versions = {p["name"]: p["version"] for p in solve["packages"]}
    assert versions["mkl"] == "2024.0.0" and versions["pytorch"] == "2.0.1"
    summary = {"date": "2026-11-06", "gpu_or_model_runs": 0, "checks": checks,
        "environment_status": "cross-platform solve only; runtime install untested",
        "cpu_fixtures": "synthetic only; never submission metrics"}
    (SUB / "preflight/preparation-audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    if any(c.get("exit_code", 0) for c in checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
