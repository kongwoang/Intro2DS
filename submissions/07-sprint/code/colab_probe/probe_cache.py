"""Measure, with upstream's own featurizer code, what the scoring run will actually put on disk.

Nothing here trains or scores. It answers three questions from issue #7:

  A. per LIT-PCBA target: how many bytes per molecule the Morgan cache really takes on disk
     (LMDB stores 8 KB values in whole 4 KB overflow pages, so payload x 1 may be wrong), built
     exactly the way eval_pcba builds it: get_featurizer(..., save_dir=<target dir>, ext="lmdb")
     followed by EmbedInMemoryDataset(...).
  B. whether anything still holds a target's cache open once the next target has started, using
     the same variable reuse as the loop in callbacks.eval_pcba (refcount only, no gc.collect).
  C. bytes per molecule / per residue of the two MERGED caches (process_merged_drugs and
     process_merged_targets), on a random sample, plus their throughput, so the full sizes and
     the featurisation time can be extrapolated instead of guessed.

Run from /content with the venv python. All probe files live under /content/probe and are deleted
at the end; data/lit_pcba itself is never written to.
"""
import gc
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path("/content/panspecies-dti")
PROBE = Path("/content/probe")
OUT = Path("/content/drive/MyDrive/sprint/a2/probe_result.json")
sys.path.insert(0, str(REPO))

# same import order as upstream (callbacks.py): datamodules -> featurizers -> utils.
# Importing ultrafast.utils first hits a circular import (utils imports featurizers, which
# imports canonicalize back from the half-initialised utils).
from ultrafast.datamodules import EmbedInMemoryDataset, embed_collate_fn  # noqa: E402
from ultrafast.utils import get_featurizer  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from functools import partial  # noqa: E402

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
res = {"device": str(device)}


def disk_bytes(p):
    """(bytes actually allocated on disk, apparent size) for a file or directory."""
    used = int(subprocess.run(["du", "-sB1", str(p)], capture_output=True, text=True).stdout.split()[0])
    app = int(subprocess.run(["du", "-sb", str(p)], capture_output=True, text=True).stdout.split()[0])
    return used, app


def holders(path):
    """Open file descriptors and memory maps of this process that point under `path`."""
    path = str(Path(path).resolve())
    fds = []
    for fd in os.listdir("/proc/self/fd"):
        try:
            t = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            continue
        if t.startswith(path):
            fds.append(t)
    maps = sorted({l.split()[-1] for l in open("/proc/self/maps") if path in l})
    return {"fds": fds, "maps": maps}


def read_target(tdir):
    """Exactly how eval_pcba reads a target."""
    act, alls = set(), []
    for line in open(f"{tdir}/actives.smi"):
        s = line.strip().split(" ")[0]
        act.add(s)
        alls.append(s)
    for line in open(f"{tdir}/inactives.smi"):
        alls.append(line.strip().split(" ")[0])
    return np.array(alls)


if PROBE.exists():
    shutil.rmtree(PROBE)
PROBE.mkdir(parents=True)

# ---------------------------------------------------------------- A + B: per-target eval cache
pcba = PROBE / "lit_pcba"
pcba.mkdir()
for t in ("TP53", "PPARG"):
    shutil.copytree(REPO / "data/lit_pcba" / t, pcba / t)

A = {}
drug_featurizer = dataset = dataloader = None
for i, target in enumerate(("TP53", "PPARG")):
    out_dir = f"{pcba}/{target}"
    all_smiles = read_target(out_dir)
    t0 = time.time()
    # --- the same calls, in the same order, as callbacks.eval_pcba ---
    drug_featurizer = get_featurizer("MorganFeaturizer", save_dir=out_dir, batch_size=2048 * 8, ext="lmdb")
    drug_featurizer = drug_featurizer.to(device)
    if i == 1:
        # the previous target's featurizer has just been replaced, as at the top of the loop
        A["after_next_featurizer_created__TP53_holders"] = holders(pcba / "TP53")
    dataset = EmbedInMemoryDataset(all_smiles, drug_featurizer)
    collate_fn = partial(embed_collate_fn, moltype="drug")
    dataloader = DataLoader(dataset, batch_size=2048, shuffle=False, collate_fn=collate_fn)
    for mols in dataloader:
        pass
    secs = time.time() - t0
    lmdb_dir = Path(out_dir) / "Morgan_features.lmdb"
    used, app = disk_bytes(lmdb_dir)
    n_unique = len({hashlib.md5(s.encode()).hexdigest() for s in all_smiles})
    A[target] = {"n_lines": int(len(all_smiles)), "n_unique": n_unique, "seconds": round(secs, 1),
                 "lmdb_disk_bytes": used, "lmdb_apparent_bytes": app,
                 "disk_bytes_per_molecule": round(used / n_unique, 1),
                 "files": sorted(os.listdir(out_dir))}
    if i == 0:
        A["while_in_use__TP53_holders"] = holders(pcba / "TP53")
    # eval_pcba then rebinds `dataset` / `dataloader` to the target-sequence ones
    dataset = None
    dataloader = None

A["end_of_loop__TP53_holders"] = holders(pcba / "TP53")
before = shutil.disk_usage("/content").free
shutil.rmtree(pcba / "TP53")
after = shutil.disk_usage("/content").free
A["delete_TP53_freed_bytes"] = after - before
res["A_B_per_target"] = A
del drug_featurizer
gc.collect()

# ---------------------------------------------------------------- C: MERGED caches on a sample
merged = REPO / "data/MERGED/huge_data"
work = PROBE / "merged"
(work / "data/MERGED/huge_data").mkdir(parents=True)
os.chdir(work)  # process_merged_* write to the relative path data/MERGED/huge_data/

random.seed(0)
id_to_smiles = np.load(merged / "id_to_smiles.npy", allow_pickle=True).item()
ids = random.sample(sorted(id_to_smiles), 50_000)
sample_smi = {k: id_to_smiles[k] for k in ids}
fz = get_featurizer("MorganFeaturizer", save_dir=work / "data/MERGED/huge_data", n_jobs=0)
t0 = time.time()
fz.process_merged_drugs(sample_smi)
secs = time.time() - t0
used, app = disk_bytes(work / "data/MERGED/huge_data/smiles.lmdb")
res["C_merged_morgan"] = {"n_sample": len(sample_smi), "seconds": round(secs, 1),
                          "disk_bytes": used, "apparent_bytes": app,
                          "disk_bytes_per_molecule": round(used / len(sample_smi), 1),
                          "n_total": len(id_to_smiles),
                          "extrapolated_total_GB": round(used / len(sample_smi) * len(id_to_smiles) / 1e9, 1),
                          "extrapolated_hours": round(secs / len(sample_smi) * len(id_to_smiles) / 3600, 2)}
del fz, id_to_smiles
gc.collect()

id_to_sap = np.load(merged / "id_to_saprot_sequence.npy", allow_pickle=True).item()
kept = {k: v for k, v in id_to_sap.items() if not any(c.isdigit() for c in v)}


def n_tokens(seq, max_len=1024):
    if seq.isupper() and "#" not in seq:
        seq = "#".join(seq) + "#"
    if len(seq) > max_len - 2:
        seq = seq[: max_len * 2 - 2]
    return len(seq) // 2


total_res = sum(n_tokens(v) for v in kept.values())
pids = random.sample(sorted(kept), 200)
sample_sap = {k: kept[k] for k in pids}
sample_res = sum(n_tokens(v) for v in sample_sap.values())
t0 = time.time()
sp = get_featurizer("SaProtFeaturizer", save_dir=work / "data/MERGED/huge_data")
load_secs = time.time() - t0
t0 = time.time()
sp.process_merged_targets(sample_sap)
secs = time.time() - t0
used, app = disk_bytes(work / "data/MERGED/huge_data/SaProt_targets.lmdb")
w_used, _ = disk_bytes(work / "SaProt_650M_AF2.pt")
res["C_merged_saprot"] = {"n_sample": len(sample_sap), "sample_residues": sample_res,
                          "seconds": round(secs, 1), "model_load_seconds": round(load_secs, 1),
                          "disk_bytes": used, "apparent_bytes": app,
                          "disk_bytes_per_residue": round(used / sample_res, 1),
                          "n_total": len(kept), "total_residues": total_res,
                          "extrapolated_total_GB": round(used / sample_res * total_res / 1e9, 1),
                          "extrapolated_hours": round(secs / sample_res * total_res / 3600, 2),
                          "saprot_weights_disk_bytes": w_used}

# ---------------------------------------------------------------- headroom on this machine
os.chdir("/content")
res["disk_free_GB_now"] = round(shutil.disk_usage("/content").free / 1e9, 1)
res["du"] = subprocess.run("du -sh /root/.cache /usr/local/lib/python3*/dist-packages "
                           "/content/venv 2>/dev/null", shell=True, capture_output=True,
                           text=True).stdout
shutil.rmtree(PROBE)
res["disk_free_GB_after_cleanup"] = round(shutil.disk_usage("/content").free / 1e9, 1)

OUT.write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
