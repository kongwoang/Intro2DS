"""Equivalence check for the featurizers.py patch: per-target SaProt LMDBs built before and after it.

The patch passes seq_func (SaProtFeaturizer.prepare_string) into process_lmdb, so both the md5 key and
the featurised string are the prepared sequence. For every sequence that prepare_string leaves
unchanged, key and features must be identical before and after; only the over-long sequences of
MTORC1 and PKM2 may differ (they get new keys, which is the fix). This compares, per target, every key
present in both caches, byte for byte, and lists the keys that exist on one side only.

    python compare_saprot.py OLD_LIT_PCBA_DIR NEW_LIT_PCBA_DIR OUT_JSON
"""
import json
import sys
from pathlib import Path

import numpy as np
import pyxis as px

old_dir, new_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
res, all_ok = {}, True
targets = sorted(p.name for p in new_dir.iterdir() if (p / "SaProt_features.lmdb").exists())
res["targets_without_old_cache"] = [t for t in targets if not (old_dir / t / "SaProt_id_to_idx.npy").exists()]
for t in targets:
    if t in res["targets_without_old_cache"]:
        continue
    o_idx = np.load(old_dir / t / "SaProt_id_to_idx.npy", allow_pickle=True).item()
    n_idx = np.load(new_dir / t / "SaProt_id_to_idx.npy", allow_pickle=True).item()
    o_db = px.Reader(dirpath=str(old_dir / t / "SaProt_features.lmdb"), lock=False)
    n_db = px.Reader(dirpath=str(new_dir / t / "SaProt_features.lmdb"), lock=False)
    shared = sorted(set(o_idx) & set(n_idx))
    identical, max_diff = 0, 0.0
    for k in shared:
        a, b = o_db[o_idx[k]]["feats"], n_db[n_idx[k]]["feats"]
        if a.shape == b.shape and a.tobytes() == b.tobytes():
            identical += 1
        else:
            max_diff = max(max_diff, float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max())
                           if a.shape == b.shape else float("inf"))
    o_db.close()
    n_db.close()
    r = {"old_keys": len(o_idx), "new_keys": len(n_idx), "shared": len(shared),
         "identical": identical, "max_abs_diff_nonidentical": max_diff,
         "only_old": sorted(set(o_idx) - set(n_idx)), "only_new": sorted(set(n_idx) - set(o_idx))}
    r["ok"] = identical == len(shared)
    all_ok &= r["ok"]
    res[t] = r
res["all_shared_keys_byte_identical"] = all_ok
out.write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
