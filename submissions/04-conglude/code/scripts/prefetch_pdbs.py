
"""Fetch the RCSB files that ConGLUDe's PDBGraphProcessor.process_pdb would fetch, in parallel.

Same URL (https://files.rcsb.org/download/<id>.pdb1) and same target (<pdb_dir>/<id>.pdb) as
PDBGraphProcessor.download_pdb, so process_pdb finds the file and skips its own one-at-a-time download.
IDs that fail here are left absent: process_pdb then tries them itself and handles the error as shipped.

    python prefetch_pdbs.py <protein_ids.txt> <pdb_dir> <threads> <report.tsv>
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

ids_path, pdb_dir, threads, report = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
ids = [l.strip() for l in open(ids_path) if l.strip()]
os.makedirs(pdb_dir, exist_ok=True)


def fetch(pid):
    if len(pid) != 4:
        return pid, "skipped (not a 4-character PDB id)"
    dst = os.path.join(pdb_dir, f"{pid}.pdb")
    if os.path.exists(dst):
        return pid, "present"
    for attempt in range(3):
        try:
            r = requests.get(f"https://files.rcsb.org/download/{pid}.pdb1", stream=True, timeout=60)
            if r.status_code != 200:
                return pid, f"http {r.status_code}"
            tmp = dst + ".part"
            with open(tmp, "wb") as f:
                for block in r.iter_content(chunk_size=1024):
                    if block:
                        f.write(block)
            os.rename(tmp, dst)
            return pid, "200"
        except Exception as e:
            err = repr(e)
            time.sleep(2 * (attempt + 1))
    return pid, f"error {err}"


t0 = time.time()
with ThreadPoolExecutor(threads) as ex, open(report, "w") as out:
    out.write(f"# fetched {time.strftime('%Y-%m-%d %H:%M:%S %Z')}\n")
    for i, (pid, status) in enumerate(ex.map(fetch, ids), 1):
        out.write(f"{pid}\t{status}\n")
        if i % 2000 == 0:
            print(f"{i}/{len(ids)} in {time.time() - t0:.0f} s", flush=True)
bad = [l for l in open(report) if not l.startswith("#") and l.split("\t")[1].strip() not in ("200", "present")]
print(f"{len(ids)} ids, {len(bad)} not fetched, {time.time() - t0:.0f} s", flush=True)
