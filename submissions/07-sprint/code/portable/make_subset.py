"""Build the A3 smoke-train root: a few dozen MERGED targets with every row that belongs to them.

The sheet says a "group" is a target: take a few dozen of the 312 targets that carry positives and
keep all of their rows, so a target's positive-to-negative structure survives. Upstream reads the
corpus from the fixed relative path data/MERGED/huge_data/, so the subset is a separate run root:
its data/MERGED/huge_data/ holds the six subset TSVs, and everything else (the id_to_*.npy maps,
the two feature LMDBs, data/lit_pcba for the MMseqs2 sequence dict, configs/, the SaProt weights) is
a symlink to the real files. Nothing is copied that the run could featurise differently.

The MERGED splits are protein-disjoint: a target that carries training rows has no val or test row at
all, so filtering all six files on the training targets leaves val and test empty and the sampler
raises "num_samples=0". Each split therefore draws its own targets: N_TARGETS from the training file
and N_HELDOUT each from the val and the test file, same seed, every row of a drawn target kept.

    python make_subset.py FULL_HUGE_DATA REPO ROOT N_TARGETS SEED [N_HELDOUT=8]
"""
import csv
import json
import os
import random
import sys
from pathlib import Path

full, repo, root = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
n_targets, seed = int(sys.argv[4]), int(sys.argv[5])
n_heldout = int(sys.argv[6]) if len(sys.argv) > 6 else 8
splits = [f"merged_{pn}_uniq_{s}_rand.tsv" for pn in ("pos", "neg") for s in ("train", "val", "test")]


def draw(split, n):
    """n targets that carry positives in this split's released file: fixed order, then a seeded draw."""
    with open(full / f"merged_pos_uniq_{split}_rand.tsv", newline="") as f:
        rd = csv.reader(f, delimiter="\t")
        col = next(rd).index("aa_seq")
        targets = sorted({r[col] for r in rd})
    return targets, sorted(random.Random(seed).sample(targets, n))


chosen_by = {}
info = {"seed": seed, "n_pos_targets": {}, "targets": {}, "rows": {}}
for split, n in (("train", n_targets), ("val", n_heldout), ("test", n_heldout)):
    pool, chosen_by[split] = draw(split, n)
    info["n_pos_targets"][split] = len(pool)
    info["targets"][split] = chosen_by[split]
chosen = chosen_by["train"]
assert not set(chosen_by["train"]) & (set(chosen_by["val"]) | set(chosen_by["test"])), "splits share a target"

hd = root / "data/MERGED/huge_data"
hd.mkdir(parents=True, exist_ok=True)
for name in splits:
    keep = set(chosen_by[name.split("_uniq_")[1].split("_")[0]])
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
    assert n_out > 0, f"{name}: the drawn targets have no rows in this file"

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
print(f"{n_heldout} val + {n_heldout} test targets drawn from their own files")
print(f"{len(chosen)} train targets: {' '.join(chosen)}")
