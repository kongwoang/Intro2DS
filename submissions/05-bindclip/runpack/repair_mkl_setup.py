"""Select a fresh pinned prefix after the pre-A1 MKL import failure; preserve old logs/cache."""
import json
from pathlib import Path
import shutil
import sys
import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("config", nargs="?", default="config.local.json")
parser.add_argument("--prefix", default="env-mkl2024")
options = parser.parse_args()
if Path(options.prefix).name != options.prefix or options.prefix in (".", ".."):
    parser.error("--prefix must be a directory basename inside work_root")
file = Path(options.config)
config = json.loads(file.read_text())
root = Path(config["work_root"]).expanduser().resolve()
if (root / config["paths"]["submission"] / "A1_env/requirements.txt").exists():
    raise SystemExit("STOP: A1 already exists; do not change the environment of a scored experiment.")
if (root / config["paths"]["output"] / "RUNNING.lock").exists():
    raise SystemExit("STOP: a run lock exists; verify the old job has ended first.")
backup = file.with_name("config.before-" + options.prefix + ".json")
if not backup.exists():
    shutil.copy2(file, backup)
config["paths"]["environment"] = options.prefix
file.write_text(json.dumps(config, indent=2) + "\n")
print("Using corrected prefix:", root / config["paths"]["environment"])
print("Previous environment, caches and failed-attempt logs are preserved.")
