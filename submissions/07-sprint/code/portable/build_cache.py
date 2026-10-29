"""Build SPRINT's two MERGED feature caches once, with exactly the calls MergedDataModule.setup makes.

The caches (data/MERGED/huge_data/smiles.lmdb and SaProt_targets.lmdb) depend only on
id_to_smiles.npy and id_to_saprot_sequence.npy, never on the training TSVs, so one build serves A2,
A3, B and every C variant. Upstream builds them lazily inside setup() and skips a cache whose path
exists, which means an interrupted build would be silently reused half-written. This script builds
them as a separate step and then, in a fresh process, checks their record counts and writes a marker;
the marker is what later steps check.

    python build_cache.py build     # featurise; skipped if the marker exists
    python build_cache.py verify    # count records in a fresh process, write the marker
    python build_cache.py check     # every run: open both caches, read a record, report sizes

Run with cwd = the upstream checkout (the cache paths are relative, as in upstream).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

CACHE = Path(os.environ["CACHE_DIR"])
MARKER = CACHE / "merged_cache_complete.json"
DRUG_LMDB = Path("data/MERGED/huge_data/smiles.lmdb")
TARGET_LMDB = Path("data/MERGED/huge_data/SaProt_targets.lmdb")
TIMES = CACHE / "merged_cache_build_times.json"


def du_bytes(p):
    return int(subprocess.run(["du", "-sB1", "-L", str(p)], capture_output=True, text=True).stdout.split()[0])


def build():
    if MARKER.exists():
        print(f"cache already built and verified, skipping:\n{MARKER.read_text()}")
        return
    for p in (DRUG_LMDB, TARGET_LMDB):
        if p.exists():
            sys.exit(f"STOP: {p} exists but {MARKER} does not, so an earlier build did not finish. "
                     f"Delete {p.resolve()} and run this step again.")
    import torch
    from omegaconf import OmegaConf
    from ultrafast.datamodules import get_task_dir, MergedDataModule  # datamodules before utils
    from ultrafast.utils import get_featurizer

    # the same objects train.py builds for `--task merged` with the default --num-workers 0
    config = OmegaConf.load("configs/saprot_agg_config.yaml")
    num_workers = 0
    task_dir = get_task_dir("merged")
    drug = get_featurizer(config.drug_featurizer, save_dir=task_dir, n_jobs=num_workers)
    target = get_featurizer(config.target_featurizer, save_dir=task_dir)
    dm = MergedDataModule(data_dir=task_dir, drug_featurizer=drug, target_featurizer=target,
                          device=torch.device("cuda:0"), batch_size=64, shuffle=True,
                          num_workers=num_workers, ship_model=False, similarity_threshold=0.9,
                          target_protein_id="all")
    t = {}
    t0 = time.time()
    dm.drug_featurizer.process_merged_drugs(dm.id_to_smiles)      # setup(), datamodules.py:1368
    t["drug_seconds"] = round(time.time() - t0, 1)
    t0 = time.time()
    dm.target_featurizer.process_merged_targets(dm.id_to_target)  # setup(), datamodules.py:1369
    t["target_seconds"] = round(time.time() - t0, 1)
    t["n_drugs_expected"] = len(dm.id_to_smiles)
    t["n_targets_expected"] = len(dm.id_list)
    TIMES.write_text(json.dumps(t, indent=2))
    print(json.dumps(t, indent=2))


def verify():
    if MARKER.exists():
        print(f"already verified:\n{MARKER.read_text()}")
        return
    import pyxis as px
    t = json.loads(TIMES.read_text())
    out = dict(t)
    for name, p, want in (("drug", DRUG_LMDB, t["n_drugs_expected"]),
                          ("target", TARGET_LMDB, t["n_targets_expected"])):
        r = px.Reader(dirpath=str(p), lock=False)
        try:
            n = len(r)
        except TypeError:
            n = int(r.nb_samples)
        r.close()
        out[f"n_{name}_in_lmdb"] = n
        out[f"{name}_disk_bytes"] = du_bytes(p)
        if n != want:
            sys.exit(f"STOP: {p} holds {n:,} records, expected {want:,}. The build is incomplete; "
                     f"delete {p.resolve()} and the build-times file, then build again.")
    MARKER.write_text(json.dumps(out, indent=2))
    print(f"verified, marker written to {MARKER}")
    print(json.dumps(out, indent=2))


def check():
    """Every run: open both caches with the installed lmdb, read one record, report its layout and
    both the allocated and the apparent size (they differ on a compressing filesystem)."""
    import pyxis as px
    out = {}
    for name, p in (("drug", DRUG_LMDB), ("target", TARGET_LMDB)):
        r = px.Reader(dirpath=str(p), lock=False)
        try:
            n = len(r)
        except TypeError:
            n = int(r.nb_samples)
        rec = r[0]
        r.close()
        out[name] = {"records": n,
                     "record_0": {k: {"dtype": str(getattr(v, "dtype", type(v).__name__)),
                                      "shape": list(getattr(v, "shape", [])),
                                      "nbytes": int(getattr(v, "nbytes", 0))} for k, v in rec.items()},
                     "allocated_bytes": du_bytes(p),
                     "apparent_bytes": int(subprocess.run(["du", "-sb", "-L", str(p)], capture_output=True,
                                                          text=True).stdout.split()[0])}
    out["filesystem"] = subprocess.run(["df", "-T", str(CACHE)], capture_output=True, text=True).stdout
    (CACHE / "merged_cache_check.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    {"build": build, "verify": verify, "check": check}[sys.argv[1]]()
