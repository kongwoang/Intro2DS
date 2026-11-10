"""Run unedited repository regression tests with explicit Windows tool/UTF-8 adapters."""
from pathlib import Path
import runpy
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
GNU_SORT = Path("C:/Program Files/Git/usr/bin/sort.exe")
BOOTSTRAP = '''
import runpy, subprocess, sys
original = subprocess.run
def windows_run(command, *args, **kwargs):
    if isinstance(command, list) and command and command[0] == "sort":
        command = ["C:/Program Files/Git/usr/bin/sort.exe", *command[1:]]
    return original(command, *args, **kwargs)
subprocess.run = windows_run
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
'''


def main():
    assert GNU_SORT.is_file()
    original = subprocess.run
    def isolated_run(command, *args, **kwargs):
        if isinstance(command, list) and len(command) >= 3 and command[:2] == [sys.executable, "-I"]:
            command = [sys.executable, "-I", "-X", "utf8", "-c", BOOTSTRAP, *command[2:]]
        return original(command, *args, **kwargs)
    subprocess.run = isolated_run
    for script in ("test_applier.py", "test_validator.py"):
        print("Running original", script, "with explicit GNU sort and isolated-child UTF-8")
        runpy.run_path(str(ROOT / "scripts" / script), run_name="__main__")


if __name__ == "__main__":
    main()
