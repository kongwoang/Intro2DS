"""Synthetic CPU tests for the separate post-processing recovery checks."""
import os
from pathlib import Path
import pickle
import tempfile
import unittest
import lmdb
import numpy as np
from recover_a2_results import compare, verify_no_sampling_variation


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.profile = {"target_id": "DUD-E/fixture", "n_actives": "2", "n_total": "100",
            "auroc": "0.8", "bedroc": "0.5", "ef_0.005": "1", "ef_0.01": "1", "ef_0.02": "1", "ef_0.05": "1"}
        self.full = dict(self.profile, auroc="0.80001", bedroc="0.50005")
        self.old = np.linspace(.1, .9, 100, dtype=np.float16)
        self.new = self.old.copy()
        self.new[0] += np.float16(.00048828125)
        self.labels = np.array([0] * 98 + [1, 1])

    def test_small_score_variation_keeps_full_metrics(self):
        result = compare(self.profile, self.full, self.old, self.new, self.labels, self.labels)
        self.assertLessEqual(result["max_abs_score_delta"], np.finfo(np.float16).eps)
        self.assertEqual(self.full["auroc"], "0.80001")

    def test_changed_label_is_rejected(self):
        other = self.labels.copy()
        other[0] = 1
        with self.assertRaisesRegex(RuntimeError, "labels"):
            compare(self.profile, self.full, self.old, self.new, self.labels, other)

    def test_changed_enrichment_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "ef_0.01"):
            compare(self.profile, dict(self.full, **{"ef_0.01": "2"}), self.old, self.new, self.labels, self.labels)

    def test_large_score_change_is_rejected(self):
        self.new[0] += .01
        with self.assertRaisesRegex(RuntimeError, "epsilon"):
            compare(self.profile, self.full, self.old, self.new, self.labels, self.labels)

    def test_multiple_conformers_or_large_pockets_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def store(name, value):
                with lmdb.open(str(root / name), subdir=False, map_size=1024**2) as db:
                    with db.begin(write=True) as tx:
                        tx.put(b"0", pickle.dumps(value))
            store("mols.lmdb", {"coordinates": np.zeros((1, 3, 3))})
            store("pocket.lmdb", {"pocket_atoms": ["C", "N", "H"]})
            self.assertEqual(verify_no_sampling_variation(root, "pocket.lmdb")["pocket_non_hydrogen_atom_counts"], [2])
            store("mols.lmdb", {"coordinates": np.zeros((2, 3, 3))})
            with self.assertRaisesRegex(RuntimeError, "conformers"):
                verify_no_sampling_variation(root, "pocket.lmdb")
            store("mols.lmdb", {"coordinates": np.zeros((1, 3, 3))})
            store("pocket.lmdb", {"pocket_atoms": ["C"] * 512})
            with self.assertRaisesRegex(RuntimeError, "cropping"):
                verify_no_sampling_variation(root, "pocket.lmdb")


if __name__ == "__main__":
    unittest.main(verbosity=2)
