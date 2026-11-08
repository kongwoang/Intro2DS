"""CPU-only fixture tests. No model scoring, training, downloads or external messages."""
import ast
import csv
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest

from common import Context, PACK, COLS, sha
from operations import aggregate, training_command, evaluation_command


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        config = json.loads((PACK / "config.example.json").read_text())
        config["work_root"] = str(self.root)
        path = self.root / "config.json"
        path.write_text(json.dumps(config))
        self.ctx = Context(path)
        self.ctx.smi = lambda: "CPU-only test fixture; no GPU operation"

    def tearDown(self):
        self.temp.cleanup()

    def test_legacy_torch_mkl_compatibility_pin(self):
        resolved = json.loads((PACK / "environment-resolution.json").read_text())
        versions = {package["name"]: package["version"] for package in resolved["packages"]}
        self.assertEqual(versions["mkl"], "2024.0.0")
        self.assertEqual(versions["pytorch"], "2.0.1")
        self.assertEqual(versions["pytorch-cuda"], "11.8")
        self.assertEqual(versions["rdkit"], "2022.09.5")
        self.assertEqual(versions["looseversion"], "1.1.2")

    def test_triton_pip_tools_are_exact_and_hashed(self):
        tools = json.loads((PACK / "pip-tools.json").read_text())
        self.assertEqual({p["name"]: p["version"] for p in tools}, {"cmake": "3.27.9", "lit": "16.0.6"})
        lines = [line for line in (PACK / "pip-tools.lock").read_text().splitlines() if line and not line.startswith("#")]
        self.assertEqual(len(lines), 2)
        for entry in tools:
            self.assertIn(f"{entry['name']} @ {entry['url']} --hash=sha256:{entry['sha256']}", lines)

    def test_native_dependency_drift_is_rejected(self):
        resolved = json.loads((PACK / "environment-resolution.json").read_text())
        directory = self.ctx.paths["environment"] / "conda-meta"
        directory.mkdir(parents=True)
        for package in resolved["packages"]:
            value = {key: package[key] for key in ("name", "version", "build")}
            (directory / (package["name"] + ".json")).write_text(json.dumps(value))
        self.ctx.verify_native_environment()
        value = json.loads((directory / "mkl.json").read_text())
        value["version"] = "2024.2.2"
        (directory / "mkl.json").write_text(json.dumps(value))
        with self.assertRaisesRegex(RuntimeError, "native conda packages"):
            self.ctx.verify_native_environment()

    def test_marker_skips_only_verified_outputs(self):
        source = self.root / "input"
        output = self.root / "output"
        source.write_text("source")
        with self.ctx.step("fixture", [source], [output]) as execute:
            self.assertTrue(execute)
            output.write_text("complete")
        with self.ctx.step("fixture", [source], [output]) as execute:
            self.assertFalse(execute)
        output.write_text("corrupted")
        with self.assertRaisesRegex(RuntimeError, "output is missing or altered"):
            with self.ctx.step("fixture", [source], [output]):
                self.fail("corruption should abort")

    def test_failed_step_has_no_success_marker(self):
        with self.assertRaisesRegex(RuntimeError, "intentional fixture"):
            with self.ctx.step("failure"):
                raise RuntimeError("intentional fixture")
        self.assertFalse((self.ctx.out / "markers/failure.json").exists())
        self.assertEqual(json.loads((self.ctx.out / "timings.json").read_text())[-1]["status"], "failed")

    def test_aggregate_requires_exact_targets(self):
        directory = self.root / "targets"
        directory.mkdir()
        for target in ("DUD-E/a", "DUD-E/b"):
            name = hashlib.sha256(target.encode()).hexdigest()
            with (directory / (name + ".csv")).open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(COLS)
                writer.writerow([target, 2, 10, .5, .2, 1, 1, 1, 1])
        aggregate(directory, self.root / "all.csv", ["DUD-E/a", "DUD-E/b"])
        with self.assertRaisesRegex(RuntimeError, "Target mismatch"):
            aggregate(directory, self.root / "all.csv", ["DUD-E/a", "DUD-E/b", "DUD-E/c"])

    def test_commands_preserve_released_recipe(self):
        command = [str(x) for x in training_command(self.ctx, self.root / "data", self.root / "ckpt")]
        for flag, value in (("--batch-size", "48"), ("--update-freq", "4"), ("--seed", "42"),
                            ("--max-epoch", "200"), ("--patience", "2000"),
                            ("--best-checkpoint-metric", "valid_bedroc")):
            self.assertEqual(command[command.index(flag) + 1], value)
        self.assertFalse(any(value.startswith("--reset-") for value in command))
        evaluation = [str(x) for x in evaluation_command(self.ctx, self.root / "chosen.pt")]
        self.assertEqual(evaluation[evaluation.index("--path") + 1], str(self.root / "chosen.pt"))
        self.assertEqual(evaluation.count(str(self.ctx.paths["training"])), 1)

    def test_config_cannot_escape_work_root(self):
        value = dict(self.ctx.config)
        value["paths"]["upstream"] = "../elsewhere"
        file = self.root / "bad.json"
        file.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, "escapes"):
            Context(file)

    def test_real_variant_applier_preserves_payload_and_rejects_bad_source(self):
        import lmdb
        import importlib.util
        file = PACK / "study/tools/apply_variant.py"
        spec_module = importlib.util.spec_from_file_location("fixture_applier", file)
        module = importlib.util.module_from_spec(spec_module)
        spec_module.loader.exec_module(module)
        values = [{"smi": f"C{'C' * i}", "pocket": f"p{i}", "extra": [i, i + 1]} for i in range(8)]
        payloads = [pickle.dumps(v, protocol=4) for v in values]
        source = self.root / "source.lmdb"
        with lmdb.open(str(source), subdir=False, map_size=1024**2) as db:
            with db.begin(write=True) as tx:
                for i, value in enumerate(payloads):
                    tx.put(str(i).encode(), value)
        digest = lambda indices: module.content_digest_records([(values[i]["smi"], values[i]["pocket"]) for i in indices])
        selected = [0, 2, 4]
        spec = {"variant_id": "cpu-fixture", "format": "lmdb", "operation": "keep_indices", "indices": selected,
            "source": {"n_records": 8, "record_fields": sorted(values[0]), "content_digest": digest(range(8))},
            "expected_output": {"n_records": len(selected), "content_digest": digest(selected)}}
        spec_path = self.root / "spec.json"
        spec_path.write_text(json.dumps(spec))
        output = self.root / "filtered.lmdb"
        result = subprocess.run([sys.executable, str(file), "--check-source", str(spec_path), str(source)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        if os.name == "nt":
            # Linux maps the applier's 1-TiB virtual LMDB sparsely; Windows may
            # reserve disk space. Cap only the synthetic fixture's map, never
            # the bundled applier or any real-data run.
            from unittest.mock import patch
            original_open = lmdb.open
            def fixture_open(*args, **kwargs):
                if "map_size" in kwargs:
                    kwargs["map_size"] = min(kwargs["map_size"], 16 * 1024**2)
                return original_open(*args, **kwargs)
            with patch.object(lmdb, "open", fixture_open):
                module.do_lmdb(spec, source, output)
        else:
            module.do_lmdb(spec, source, output)
        with lmdb.open(str(output), subdir=False, readonly=True, lock=False) as db:
            with db.begin() as tx:
                self.assertEqual([value for _, value in tx.cursor()], [payloads[i] for i in selected])
        spec["source"]["content_digest"] = "0" * 64
        spec_path.write_text(json.dumps(spec))
        bad_output = self.root / "bad.lmdb"
        result = subprocess.run([sys.executable, str(file), str(spec_path), str(source), str(bad_output)], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(bad_output.exists())

    def test_print_only_patch_ast_and_dump(self):
        # Preparation-only source is supplied by the laptop audit command.
        original_path = os.environ.get("BINDCLIP_TEST_ORIGINAL")
        patched_path = os.environ.get("BINDCLIP_TEST_PATCHED")
        if not original_path or not patched_path:
            self.skipTest("set BINDCLIP_TEST_ORIGINAL and BINDCLIP_TEST_PATCHED for upstream AST audit")
        original = ast.parse(Path(original_path).read_text(encoding="utf-8"))
        patched = ast.parse(Path(patched_path).read_text(encoding="utf-8"))

        class RemoveOnlyDump(ast.NodeTransformer):
            def visit_FunctionDef(self, node):
                if node.name == "_dump_bindclip_target":
                    return None
                return self.generic_visit(node)

            def visit_Expr(self, node):
                if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == "_dump_bindclip_target":
                    return None
                return self.generic_visit(node)

        stripped = RemoveOnlyDump().visit(ast.parse(Path(patched_path).read_text(encoding="utf-8")))
        self.assertEqual(ast.dump(original), ast.dump(stripped))
        helper = next(n for n in patched.body if isinstance(n, ast.FunctionDef) and n.name == "_dump_bindclip_target")
        import numpy as np
        namespace = {"os": os, "np": np}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[helper], type_ignores=[])), "dump-only", "exec"), namespace)
        before = os.environ.get("BINDCLIP_TARGET_DIR")
        os.environ["BINDCLIP_TARGET_DIR"] = str(self.root / "dump")
        try:
            labels = np.array([1, 0, 0], dtype=np.int32)
            scores = np.array([.7, .8, .1], dtype=np.float32)
            namespace["_dump_bindclip_target"]("DUD-E", "fixture", labels, scores, .5, .2,
                {"0.005": 1., "0.01": 2., "0.02": 3., "0.05": 4.})
            archive = next((self.root / "dump").glob("*.npz"))
            with np.load(archive, allow_pickle=False) as loaded:
                np.testing.assert_array_equal(loaded["labels"], labels)
                np.testing.assert_array_equal(loaded["scores"], scores)
            row = aggregate(self.root / "dump", self.root / "dump.csv", ["DUD-E/fixture"])[0]
            self.assertEqual(row["n_actives"], "1")
            self.assertEqual(row["ef_0.05"], "4.0")
        finally:
            if before is None:
                os.environ.pop("BINDCLIP_TARGET_DIR", None)
            else:
                os.environ["BINDCLIP_TARGET_DIR"] = before


if __name__ == "__main__":
    unittest.main(verbosity=2)
