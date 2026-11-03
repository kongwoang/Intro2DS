"""Read epoch length, steps per second and wall clock out of an ultrafast-train log.

Lightning's progress bar ends each training epoch with a line such as
    Epoch 0: 100%|...| 43211/43211 [41:07<00:00, 17.51it/s, ...]
The last such line per epoch gives steps, elapsed time and rate. The log footer written by
run_and_stop.py gives the whole command's wall clock, which also covers setup (reading the TSVs,
the MMseqs2 filter, loading SaProt).

    python parse_train_log.py LOG [OUT_JSON]
"""
import json
import re
import sys

text = open(sys.argv[1], errors="replace").read()
parts = re.split(r"[\r\n]+", text)


def secs(s):
    n = [int(x) for x in s.split(":")]
    return n[0] * 3600 + n[1] * 60 + n[2] if len(n) == 3 else n[0] * 60 + n[1]


epochs = {}
for ln in parts:
    m = re.search(r"Epoch (\d+):\s+(\d+)%\|[^|]*\|\s*(\d+)/(\d+) \[([\d:]+)<([\d:?]+),\s*([\d.]+)(it/s|s/it)", ln)
    if m:
        e = int(m.group(1))
        rate = float(m.group(7))
        epochs[e] = {"pct": int(m.group(2)), "step": int(m.group(3)), "steps_per_epoch": int(m.group(4)),
                     "elapsed_s": secs(m.group(5)),
                     "steps_per_s": rate if m.group(8) == "it/s" else 1 / rate}
out = {"epochs": epochs}
m = re.search(r"wall clock (\d+) s", text)
if m:
    out["command_wall_clock_s"] = int(m.group(1))
for k, pat in (("rows_after_mmseqs", r"Hard-removed excluded proteins for ship-mode: pos (\d+)->(\d+), neg (\d+)->(\d+)"),
               ("mmseqs_excluded", r"Found (\d+) similar sequences to exclude")):
    m = re.search(pat, text)
    if m:
        out[k] = [int(x) for x in m.groups()]
if epochs:
    e = epochs[max(epochs)]
    out["extrapolated_epoch_s"] = round(e["steps_per_epoch"] / e["steps_per_s"], 1)
print(json.dumps(out, indent=2))
if len(sys.argv) > 2:
    open(sys.argv[2], "w").write(json.dumps(out, indent=2))
# fail loudly, with the text that could not be parsed (RUNPACK rule 6)
assert epochs, ("no Lightning 'Epoch N: ...| step/steps [elapsed<left, rate]' progress line found; "
                "last 40 log lines:\n" + "\n".join(parts[-40:]))
