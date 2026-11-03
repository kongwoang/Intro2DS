"""Run a command with its output in a log file, and stop it once the log shows a given line.

A2 needs exactly this: the repository has no evaluation-only entry point, so the released checkpoint
is scored by starting a run with --checkpoint and reading the first PCBA block, which Lightning's
sanity-check validation prints before any optimizer step. Once that block is complete there is
nothing left to learn from the run, so it is stopped instead of training a full epoch.

    python run_and_stop.py --log LOG --step NAME [--until REGEX [--until-count N]] [--grace SECONDS] \
        -- command args...

Without --until the command simply runs to completion. The child's exit code (or the signal that
stopped it) and the wall clock are appended to the log, and one record per step (step, start and end
in UTC, wall clock, GPU index, exit, how it ended, and nvidia-smi for every GPU and process at start
and end) is written to $OUT/timings.json, replacing an
earlier record of the same step, so the numbers can be read back later against a shared GPU.
Exit status: 0 if the command finished on its own with 0, or was stopped after REGEX appeared;
1 otherwise.
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--log", required=True)
ap.add_argument("--step", required=True, help="name of this step in $OUT/timings.json")
ap.add_argument("--until", default=None, help="stop the command once log lines match this")
ap.add_argument("--until-count", type=int, default=1,
                help="how many matching lines to wait for (A2 over all 15 targets: 15, one per target)")
ap.add_argument("--grace", type=int, default=120,
                help="seconds to keep it running after the match, so the log shows what came next")
ap.add_argument("cmd", nargs=argparse.REMAINDER)
a = ap.parse_args()
cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd

os.makedirs(os.path.dirname(os.path.abspath(a.log)), exist_ok=True)


def smi_snapshot():
    """All GPUs and every process on them, so contention on a shared box is on the record."""
    out = {}
    for key, args in (("gpus", ["--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
                                "--format=csv,noheader"]),
                      ("processes", ["--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                                     "--format=csv,noheader"])):
        try:
            r = subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=60)
            out[key] = r.stdout.strip().splitlines() if r.returncode == 0 else f"exit {r.returncode}: {r.stderr.strip()}"
        except (OSError, subprocess.TimeoutExpired) as e:   # cosmetic: never fatal (RUNPACK rule 6)
            out[key] = f"nvidia-smi unavailable: {e}"
    return out


env = dict(os.environ, PYTHONUNBUFFERED="1")
smi_start = smi_snapshot()
t0 = time.time()
started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0))
with open(a.log, "w") as log:
    log.write(f"$ {' '.join(cmd)}\n# started {time.strftime('%Y-%m-%d %H:%M:%S %Z')}\n")
    log.flush()
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)

pat = re.compile(a.until) if a.until else None
matched_at = None
while p.poll() is None:
    time.sleep(10)
    if pat and matched_at is None:
        with open(a.log, errors="replace") as f:
            if len(pat.findall(f.read())) >= a.until_count:
                matched_at = time.time()
                print(f"matched {a.until!r} x{a.until_count} after {matched_at - t0:.0f} s; "
                      f"stopping in {a.grace} s", flush=True)
    if matched_at is not None and time.time() - matched_at >= a.grace:
        os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(timeout=120)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
        break

rc = p.returncode
secs = time.time() - t0
with open(a.log, "a") as log:
    how = "stopped after match" if matched_at is not None else "finished"
    log.write(f"\n# {how}; exit {rc}; wall clock {secs:.0f} s ({secs / 3600:.3f} h)\n")
print(f"{'stopped after match' if matched_at is not None else 'finished'}: exit {rc}, "
      f"{secs / 3600:.3f} h, log {a.log}")

tpath = os.path.join(os.environ.get("OUT", os.path.dirname(os.path.abspath(a.log))), "timings.json")
try:
    records = json.load(open(tpath))
except (OSError, ValueError):
    records = []
records = [r for r in records if r.get("step") != a.step]
records.append({"step": a.step, "started_utc": started,
                "ended_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "wall_clock_s": round(secs, 1), "wall_clock_h": round(secs / 3600, 4),
                "gpu_index": os.environ.get("CUDA_VISIBLE_DEVICES"), "exit": rc,
                "ended_by": "stopped after match" if matched_at is not None else "finished",
                "log": a.log, "nvidia_smi_start": smi_start, "nvidia_smi_end": smi_snapshot()})
with open(tpath, "w") as f:
    json.dump(records, f, indent=2)
sys.exit(0 if (matched_at is not None or rc == 0) else 1)
