"""Turn the first PCBA block of an ultrafast-train log into per_target.csv, and check the ordering.

callbacks.eval_pcba prints one block per target and then an average block, every time validation
ends. The first time is Lightning's sanity check, before any optimizer step. This script takes the
first complete set of 15 target blocks, joins them with the evaluator's own n_actives / n_total
(count_pcba.py), recomputes the means and compares them with the printed average, and reports
whether any training-step progress line appears before that first block.

    python parse_pcba_log.py LOG COUNTS_CSV OUT_DIR
"""
import csv
import json
import re
import sys
from pathlib import Path

log_path, counts_path, out_dir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
out_dir.mkdir(parents=True, exist_ok=True)
text = open(log_path, errors="replace").read()
lines = re.split(r"[\r\n]+", text)

blocks, avg, order = {}, {}, {}
cur = None
for i, ln in enumerate(lines):
    m = re.search(r"\[PCBA Eval - Epoch (\d+)\] Target: (\S+)", ln)
    if m:
        if "first_pcba_line" not in order:
            order["first_pcba_line"] = i
            order["first_pcba_epoch_label"] = int(m.group(1))
        if m.group(2) in blocks:      # a second pass has started; keep only the first
            break
        cur = blocks.setdefault(m.group(2), {})
        continue
    if re.search(r"\[PCBA Eval - Epoch \d+\] AVERAGE ACROSS (\d+) TARGETS", ln):
        order["first_average_line"] = i
        cur = avg
        continue
    m = re.match(r"\s*(Average )?(AUROC|BEDROC_85|EF_0\.005|EF_0\.01|EF_0\.05):\s+([-\d.eE+naN]+)", ln)
    if m and cur is not None:
        cur[m.group(2)] = float(m.group(3))
        if cur is avg and len(avg) == 5:
            break

for i, ln in enumerate(lines):
    if "Sanity Checking" in ln and "first_sanity_line" not in order:
        order["first_sanity_line"] = i
    m = re.search(r"Epoch 0:\s+\d+%\|[^|]*\|\s*(\d+)/(\d+)", ln)
    if m and int(m.group(1)) > 0 and "first_training_step_line" not in order:
        order["first_training_step_line"] = i
order["training_step_before_first_pcba_block"] = (
    "first_training_step_line" in order
    and order["first_training_step_line"] < order.get("first_pcba_line", 10 ** 12))

counts = {r["target_id"]: r for r in csv.DictReader(open(counts_path))}
cols = ["target_id", "n_actives", "n_total", "auroc", "bedroc", "ef_0.005", "ef_0.01", "ef_0.02",
        "ef_0.05"]
rows = []
for t in sorted(blocks):
    b, c = blocks[t], counts[t]
    rows.append({"target_id": t, "n_actives": c["n_actives"], "n_total": c["n_total"],
                 "auroc": b["AUROC"], "bedroc": b["BEDROC_85"], "ef_0.005": b["EF_0.005"],
                 "ef_0.01": b["EF_0.01"], "ef_0.02": "", "ef_0.05": b["EF_0.05"]})
with open(out_dir / "per_target.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)

key = {"auroc": "AUROC", "bedroc": "BEDROC_85", "ef_0.005": "EF_0.005", "ef_0.01": "EF_0.01",
       "ef_0.05": "EF_0.05"}
means = {k: sum(r[k] for r in rows) / len(rows) for k in key} if rows else {}
summary = {
    "n_targets": len(rows),
    "means_recomputed": {k: round(v, 6) for k, v in means.items()},
    "means_printed": {k: avg.get(v) for k, v in key.items()},
    "means_agree_to_4dp": all(abs(round(means[k], 4) - avg.get(v, float("nan"))) < 1.5e-4
                              for k, v in key.items()) if rows and len(avg) == 5 else False,
    "ordering": order,
}
pub = {"auroc": 73.4, "bedroc": 12.3, "ef_0.005": 15.90, "ef_0.01": 10.78, "ef_0.05": 5.29}
if rows:
    summary["vs_table2"] = {}
    for k, p in pub.items():
        ours = means[k] * 100 if k in ("auroc", "bedroc") else means[k]
        summary["vs_table2"][k] = {"ours": round(ours, 3), "paper": p,
                                   "relative_gap_pct": round((ours - p) / p * 100, 2)}
(out_dir / "pcba_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
if len(rows) != 15:
    sys.exit(f"STOP: found {len(rows)} target blocks, expected 15")
