"""Capture diagnostics without claiming a completed environment or scoring run."""
import argparse
import ast
import json
from pathlib import Path
import subprocess
import sys


def capture(command, cwd=None):
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=60)
    return {"command": command, "exit_code": result.returncode,
            "stdout": result.stdout, "stderr": result.stderr}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    args = parser.parse_args()
    upstream = args.upstream.resolve()
    output = Path(__file__).resolve().parents[1] / "preflight"
    output.mkdir(exist_ok=True)
    diagnostics = {
        "status": "incomplete; no model evaluation or training performed",
        "python": sys.version,
        "upstream": capture(["git", "rev-parse", "HEAD"], upstream),
        "gpu": capture(["nvidia-smi"]),
        "gpu_name": capture(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"]),
        "model_import": capture([sys.executable, "-c",
            "import unimol; import torch; print(torch.__version__); "
            "print(torch.version.cuda); print(torch.cuda.is_available())"], upstream),
        "host_torch": capture([sys.executable, "-c",
            "import torch; print(torch.__version__); print(torch.version.cuda); "
            "print(torch.cuda.is_available())"]),
    }
    task = upstream / "unimol/tasks/drugclip.py"
    tree = ast.parse(task.read_text(encoding="utf-8"))
    diagnostics["bedroc_calls"] = [
        {"file": "unimol/tasks/drugclip.py", "line": node.lineno,
         "call": ast.unparse(node)}
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id == "CalcBEDROC"
    ]
    diagnostics["test_dispatch"] = [
        {"line": i, "text": line}
        for i, line in enumerate((upstream / "unimol/test.py").read_text().splitlines(), 1)
        if "test_task" in line or "choices=" in line
    ]
    diagnostics["training_configuration"] = [
        {"line": i, "text": line}
        for i, line in enumerate((upstream / "bindclip.sh").read_text().splitlines(), 1)
        if any(term in line for term in ("epoch=", "batch_size=", "update_freq=",
                                        "--seed", "--patience", "checkpoint-metric"))
    ]
    (output / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
    (output / "nvidia-smi.txt").write_text(diagnostics["gpu"]["stdout"], encoding="utf-8")
    (output / "import_test.txt").write_text(
        diagnostics["model_import"]["stdout"] + diagnostics["model_import"]["stderr"], encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
