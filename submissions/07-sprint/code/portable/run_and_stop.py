"""Run a command with its output in a log file, and stop it once the log shows a given line.

A2 needs exactly this: the repository has no evaluation-only entry point, so the released checkpoint
is scored by starting a run with --checkpoint and reading the first PCBA block, which Lightning's
sanity-check validation prints before any optimizer step. Once that block is complete there is
nothing left to learn from the run, so it is stopped instead of training a full epoch.

    python run_and_stop.py --log LOG --until REGEX [--grace SECONDS] -- command args...

Without --until the command simply runs to completion. The child's exit code (or the signal that
stopped it) and the wall clock are appended to the log. Exit status: 0 if the command finished on
its own with 0, or was stopped after REGEX appeared; 1 otherwise.
"""
import argparse
import os
import re
import signal
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--log", required=True)
ap.add_argument("--until", default=None, help="stop the command once a log line matches this")
ap.add_argument("--grace", type=int, default=120,
                help="seconds to keep it running after the match, so the log shows what came next")
ap.add_argument("cmd", nargs=argparse.REMAINDER)
a = ap.parse_args()
cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd

os.makedirs(os.path.dirname(os.path.abspath(a.log)), exist_ok=True)
env = dict(os.environ, PYTHONUNBUFFERED="1")
t0 = time.time()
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
            if pat.search(f.read()):
                matched_at = time.time()
                print(f"matched {a.until!r} after {matched_at - t0:.0f} s; stopping in {a.grace} s",
                      flush=True)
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
sys.exit(0 if (matched_at is not None or rc == 0) else 1)
