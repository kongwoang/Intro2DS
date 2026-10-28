"""Build the A3 smoke-train root: a few dozen MERGED targets with every row that belongs to them.

The sheet says a "group" is a target: take a few dozen of the 312 targets that carry positives and
keep all of their rows, so a target's positive-to-negative structure survives. Upstream reads the
corpus from the fixed relative path data/MERGED/huge_data/, so the subset is a separate run root:
its data/MERGED/huge_data/ holds the six subset TSVs, and everything else (the id_to_*.npy maps,
the two feature LMDBs, data/lit_pcba for the MMseqs2 sequence dict, configs/, the SaProt weights) is
a symlink to the real files. Nothing is copied that the run could featurise differently.

    python make_subset.py FULL_HUGE_DATA REPO ROOT N_TARGETS SEED
"""
import csv
import json
import os
import random
import sys
from pathlib import Path

full, repo, root = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
n_targets, seed = int(sys.argv[4]), int(sys.argv[5])
splits = [f"merged_{pn}_uniq_{s}_rand.tsv" for pn in ("pos", "neg") for s in ("train", "val", "test")]

# targets that carry positives in the released training file, in a fixed order, then a seeded draw
with open(full / "merged_pos_uniq_train_rand.tsv", newline="") as f:
    rd = csv.reader(f, delimiter="\t")
    header = next(rd)
    col = header.index("aa_seq")
    pos_targets = sorted({r[col] for r in rd})
chosen = sorted(random.Random(seed).sample(pos_targets, n_targets))

hd = root / "data/MERGED/huge_data"
hd.mkdir(parents=True, exist_ok=True)
info = {"n_pos_train_targets": len(pos_targets), "seed": seed, "targets": chosen, "rows": {}}
keep = set(chosen)
for name in splits:
    n_in = n_out = 0
    with open(full / name, newline="") as fi, open(hd / name, "w", newline="") as fo:
        rd = csv.reader(fi, delimiter="\t")
        w = csv.writer(fo, delimiter="\t", lineterminator="\n")
        h = next(rd)
        w.writerow(h)
        c = h.index("aa_seq")
        for r in rd:
            n_in += 1
            if r[c] in keep:
                w.writerow(r)
                n_out += 1
    info["rows"][name] = {"full": n_in, "subset": n_out}

for p in full.iterdir():                       # npy maps, feature LMDBs, scripts: link, never copy
    if p.name not in splits and not (hd / p.name).exists():
        os.symlink(p.resolve(), hd / p.name)
for rel in ("configs", "data/lit_pcba", "SaProt_650M_AF2.pt"):
    dst = root / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        os.symlink((repo / rel).resolve(), dst)

(root / "subset.json").write_text(json.dumps(info, indent=2))
print(json.dumps({k: v for k, v in info.items() if k != "targets"}, indent=2))
print(f"{len(chosen)} targets: {' '.join(chosen)}")
