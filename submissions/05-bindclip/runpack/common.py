"""Standard-library orchestration, provenance, timing and idempotent steps."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

PACK = Path(__file__).resolve().parent
UPSTREAM_URL = "https://github.com/anjie-qiao/BindCLIP"
UPSTREAM_SHA = "356ea5cedd41e04c28703a1a6ca30b3733d3af1d"
CORE_URL = "https://github.com/dptech-corp/Uni-Core"
CORE_SHA = "ace6fae1c8479a9751f2bb1e1d6e4047427bc134"
VARIANTS = ("bindclip_unimol_ligandish", "bindclip_unimol_ligandish_matched")
COLS = ["target_id", "n_actives", "n_total", "auroc", "bedroc",
        "ef_0.005", "ef_0.01", "ef_0.02", "ef_0.05"]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temp, path)


class Context:
    def __init__(self, config):
        self.config = json.loads(Path(config).read_text(encoding="utf-8"))
        self.root = Path(self.config["work_root"]).expanduser().resolve()
        self.paths = {key: (self.root / value).resolve() for key, value in self.config["paths"].items()}
        for key, path in self.paths.items():
            if not path.is_relative_to(self.root):
                raise ValueError(f"Configured {key} escapes work_root: {path}")
        self.out = self.paths["output"]
        self.out.mkdir(parents=True, exist_ok=True)
        self.sub = self.paths["submission"]
        self.env = dict(os.environ)
        self.env.update(CUDA_VISIBLE_DEVICES=str(self.config["gpu_index"]),
            OMP_NUM_THREADS="1", NCCL_ASYNC_ERROR_HANDLING="1", WANDB_MODE="disabled",
            PYTHONUNBUFFERED="1", PYTHONHASHSEED=str(self.config["seed"]))
        self.python = self.paths["environment"] / "bin/python"
        self.env["PATH"] = str(self.python.parent) + os.pathsep + os.environ.get("PATH", "")
        self.command_file = self.sub / "code/run.sh"
        self.command_file.parent.mkdir(parents=True, exist_ok=True)
        if not self.command_file.exists():
            self.command_file.write_text("#!/usr/bin/env bash\n# Actual executed commands, appended by run.py.\n", encoding="utf-8")

    def run(self, command, cwd=None, log=None, env=None, timeout=None):
        command = [str(arg) for arg in command]
        cwd = Path(cwd or self.root)
        cwd.mkdir(parents=True, exist_ok=True)
        with self.command_file.open("a", encoding="utf-8") as handle:
            handle.write("cd " + shlex.quote(str(cwd)) + "\n")
            keys = ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "NCCL_ASYNC_ERROR_HANDLING", "WANDB_MODE", "BINDCLIP_TARGET_DIR")
            effective = dict(self.env, **(env or {}))
            prefix = " ".join(key + "=" + shlex.quote(effective[key]) for key in keys if key in effective)
            handle.write(prefix + " " + shlex.join(command) + "\n")
        if log:
            Path(log).parent.mkdir(parents=True, exist_ok=True)
            with Path(log).open("w", encoding="utf-8") as handle:
                result = subprocess.run(command, cwd=cwd, env=effective, stdout=handle,
                    stderr=subprocess.STDOUT, text=True, timeout=timeout)
            output = Path(log).read_text(encoding="utf-8", errors="replace")
        else:
            result = subprocess.run(command, cwd=cwd, env=effective, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", timeout=timeout)
            output = result.stdout
        if result.returncode:
            print(output[-12000:])
            raise RuntimeError(f"Command exited {result.returncode}; full log: {log}\n{shlex.join(command)}")
        return output

    def smi(self):
        try:
            result = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=15)
            return result.stdout + result.stderr
        except (OSError, subprocess.TimeoutExpired) as error:
            return str(error)

    def signature(self, inputs):
        files = {str(path): sha(path) for path in inputs}
        payload = {"config": self.config, "files": files, "runner": sha(PACK / "run.py"),
                   "common": sha(PACK / "common.py"), "operations": sha(PACK / "operations.py")}
        if (PACK / "MANIFEST.sha256.json").exists():
            payload["bundle"] = sha(PACK / "MANIFEST.sha256.json")
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    @contextmanager
    def step(self, name, inputs=(), outputs=(), gpu=False, repeat=False):
        marker = self.out / "markers" / (name + ".json")
        signature = self.signature(inputs)
        if marker.exists():
            recorded = json.loads(marker.read_text())
            if recorded["signature"] != signature:
                raise RuntimeError(f"STOP: {name} inputs changed; preserve previous output and use a new work_root.")
            if any(not Path(path).exists() or sha(path) != digest for path, digest in recorded["outputs"].items()):
                raise RuntimeError(f"STOP: {name} output is missing or altered; inspect before resuming.")
            if not repeat:
                print(f"SKIP verified completed step: {name}")
                yield False
                return
        start = time.monotonic()
        row = {"step": name, "started_utc": datetime.now(timezone.utc).isoformat(),
               "gpu_index": self.config["gpu_index"], "nvidia_smi_before": self.smi(),
               "gpu_work": gpu, "status": "running"}
        error = None
        try:
            print(f"START {name}", flush=True)
            yield True
            for path in outputs:
                if not Path(path).is_file():
                    raise RuntimeError(f"Step {name} did not produce required output: {path}")
            write_json(marker, {"signature": signature, "outputs": {str(p): sha(p) for p in outputs}})
            row["status"] = "complete"
        except BaseException as exc:
            error = exc
            row["status"] = "failed"
            row["error"] = str(exc)
            raise
        finally:
            row["wall_clock_hours"] = (time.monotonic() - start) / 3600
            row["gpu_hours"] = row["wall_clock_hours"] if gpu else 0
            row["nvidia_smi_after"] = self.smi()
            path = self.out / "timings.json"
            previous = json.loads(path.read_text()) if path.exists() else []
            previous.append(row)
            write_json(path, previous)
            print(f"{row['status'].upper()} {name}: {row['wall_clock_hours']:.4f} h", flush=True)

    def verify_environment(self):
        self.verify_native_environment()
        baseline = self.sub / "A1_env/requirements.txt"
        if not baseline.exists():
            raise RuntimeError("A1 lockfile missing: execute setup and a1 first.")
        current = self.run([self.python, "-m", "pip", "freeze", "--all"])
        normalize = lambda s: sorted(line.strip() for line in s.splitlines() if line.strip())
        if normalize(current) != normalize(baseline.read_text()):
            raise RuntimeError("STOP: pip freeze differs from the A1 lockfile.")

    def verify_native_environment(self):
        resolution = json.loads((PACK / "environment-resolution.json").read_text())
        expected = {p["name"]: (p["version"], p["build"]) for p in resolution["packages"]}
        actual = {}
        for path in (self.paths["environment"] / "conda-meta").glob("*.json"):
            item = json.loads(path.read_text())
            actual[item["name"]] = (item["version"], item["build"])
        if actual != expected:
            changed = sorted(name for name in expected.keys() | actual.keys() if expected.get(name) != actual.get(name))
            raise RuntimeError("STOP: native conda packages differ from the explicit lock: " + ", ".join(changed))

    def verify_code(self):
        for line in (PACK / "evaluation.sha256").read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            path = self.paths["upstream"] / name
            if sha(path) != digest:
                raise RuntimeError(f"STOP: frozen evaluation code changed: {name}")

    def verify_data(self):
        manifest = json.loads((self.out / "data-files.json").read_text())
        for name, expected in manifest.items():
            if sha(name) != expected:
                raise RuntimeError(f"STOP: staged artifact changed: {name}")

    def base_summary(self, stage, steps):
        environment = json.loads((self.out / "environment.json").read_text())
        costs = json.loads((self.out / "timings.json").read_text())
        rows = [row for row in costs if any(row["step"].startswith(s) for s in steps)]
        return {"model": "BindCLIP", "assignee_id": "05-bindclip", "stage": stage,
            "environment": environment, "code": {"upstream_url": UPSTREAM_URL,
                "upstream_commit": UPSTREAM_SHA, "changes_diff_sha256": sha(PACK / "changes.diff"),
                "changes_justified": True, "frozen_sha256_file": sha(self.sub / "code/frozen.sha256")},
            "run": {"seed": 42, "checkpoint_rule": "best", "checkpoint_rule_source":
                "bindclip.sh --best-checkpoint-metric valid_bedroc --maximize-best-checkpoint-metric",
                "command_file": "code/run.sh", "wall_clock_hours": sum(r["wall_clock_hours"] for r in rows),
                "gpu_hours": sum(r["gpu_hours"] for r in rows)}, "problems": []}
