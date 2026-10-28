"""n_actives / n_total per LIT-PCBA target, counted the way callbacks.eval_pcba reads the files.

eval_pcba reads every line, keeps the first space-separated token, and labels a molecule active when
its SMILES is in the set read from actives.smi. So an inactives.smi line whose SMILES also appears
among the actives is scored as an active; n_actives here is that count, not the actives.smi line count
(both are printed).

    python count_pcba.py <pcba_dir>          # writes CSV to stdout
"""
import glob
import os
import sys

pcba_dir = sys.argv[1]
print("target_id,n_actives,n_total,actives_smi_lines,inactives_smi_lines")
for target_folder in sorted(glob.glob(f"{pcba_dir}/*")):
    if not os.path.isdir(target_folder):
        continue
    active_smiles, all_smiles = set(), []
    n_act_lines = n_inact_lines = 0
    for line in open(f"{target_folder}/actives.smi"):
        s = line.strip().split(" ")[0]
        active_smiles.add(s)
        all_smiles.append(s)
        n_act_lines += 1
    for line in open(f"{target_folder}/inactives.smi"):
        all_smiles.append(line.strip().split(" ")[0])
        n_inact_lines += 1
    n_act = sum(1 for s in all_smiles if s in active_smiles)
    print(f"{os.path.basename(target_folder)},{n_act},{len(all_smiles)},{n_act_lines},{n_inact_lines}")
