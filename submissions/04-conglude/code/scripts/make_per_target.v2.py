
"""Join n_actives / n_total onto the per-target metrics.csv written by ConGLUDe's metric class.

Counts are the non-empty lines of raw/smiles_files/<protein>/actives.txt and inactives.txt of the
benchmark, joined on metrics.csv's `protein` column. Metric values are copied as written, only renamed
to the contract's columns (protein -> target_id, auc -> auroc); ef_0.02 is not computed and left empty.
Nothing in the ConGLUDe repository is read except the benchmark files, and nothing in it is written.

Multi-PDB benchmarks (LIT-PCBA): the metric class names each target by its first PDB id, while the
SMILES directories are named by target. The optional info/target2pdb.json -- the same file
PDBGraphProcessor reads to group PDB ids into targets -- maps one to the other, and target_id is then
the target name.

    python make_per_target.py <metrics.csv> <benchmark>/raw/smiles_files <per_target.csv> [target2pdb.json]
"""
import csv, json, os, sys

metrics_csv, smiles_root, out_csv = sys.argv[1:4]
pdb2target = {}
if len(sys.argv) > 4 and os.path.exists(sys.argv[4]):
    for target, pdb_ids in json.load(open(sys.argv[4])).items():
        for pdb_id in pdb_ids:
            pdb2target[pdb_id] = target


def count(path):
    with open(path) as f:
        return sum(1 for line in f if line.strip())


dirs = sorted(os.listdir(smiles_root)) if os.path.isdir(smiles_root) else []
by_lower = {d.lower(): d for d in dirs}
cols = ["target_id", "n_actives", "n_total", "auroc", "bedroc", "ef_0.005", "ef_0.01", "ef_0.02", "ef_0.05"]
rows, unmatched = [], []
with open(metrics_csv, newline="") as f:
    for r in csv.DictReader(f):
        prot = pdb2target.get(r["protein"], r["protein"])
        if prot != r["protein"]:
            print(f"{r['protein']} -> target {prot}")
        d = prot if prot in dirs else by_lower.get(prot.lower())
        if d is None:
            unmatched.append(prot)
            n_act = n_tot = ""
        else:
            n_act = count(os.path.join(smiles_root, d, "actives.txt"))
            n_tot = n_act + count(os.path.join(smiles_root, d, "inactives.txt"))
        rows.append({"target_id": prot, "n_actives": n_act, "n_total": n_tot, "auroc": r.get("auc", ""),
                     "bedroc": r.get("bedroc", ""), "ef_0.005": r.get("ef_0.005", ""),
                     "ef_0.01": r.get("ef_0.01", ""), "ef_0.02": "", "ef_0.05": r.get("ef_0.05", "")})
with open(out_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
print(f"{out_csv}: {len(rows)} targets, {len(rows) - len(unmatched)} with counts")
if unmatched:
    print("UNMATCHED protein values (no smiles_files/<protein>/ directory):", unmatched[:30])
    print("smiles_files directories (first 30):", dirs[:30])
    sys.exit(3)
