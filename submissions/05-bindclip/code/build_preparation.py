"""Build the print-only diff and inspect cached release metadata, offline."""
import ast
import codecs
import difflib
import hashlib
import json
from pathlib import Path
import re
import subprocess

SUB = Path(__file__).resolve().parents[1]
CACHE = SUB / ".cache"
PACK = SUB / "runpack"
UPSTREAM = Path("D:/LEARN/bindclip-upstream")

DUMP = '''
def _dump_bindclip_target(benchmark, target, labels, scores, auc, bedroc, ef):
    """Write existing per-target values and raw arrays; do not recompute metrics."""
    destination = os.environ.get("BINDCLIP_TARGET_DIR")
    if not destination:
        return
    import csv
    import hashlib
    from pathlib import Path
    root = Path(destination)
    root.mkdir(parents=True, exist_ok=True)
    target_id = benchmark + "/" + str(target)
    name = hashlib.sha256(target_id.encode()).hexdigest()
    columns = ["target_id", "n_actives", "n_total", "auroc", "bedroc",
               "ef_0.005", "ef_0.01", "ef_0.02", "ef_0.05"]
    row = [target_id, int(np.sum(labels)), len(labels), auc, bedroc,
           ef["0.005"], ef["0.01"], ef["0.02"], ef["0.05"]]
    temporary = root / (name + ".csv.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerow(row)
    os.replace(temporary, root / (name + ".csv"))
    with (root / (name + ".npz.tmp")).open("wb") as handle:
        np.savez_compressed(handle, target_id=target_id, labels=labels, scores=scores)
    os.replace(root / (name + ".npz.tmp"), root / (name + ".npz"))

'''


def main():
    metadata = {}
    for path in CACHE.glob("*-drive.html"):
        match = re.search(r"window\['_DRIVE_ivd'\] = '(.*?)';", path.read_text(encoding="utf-8"))
        if not match:
            raise ValueError(f"Drive response has no inventory: {path}")
        data = json.loads(codecs.decode(match.group(1).replace(r"\/", "/"), "unicode_escape"))
        metadata[path.stem] = [{"id": row[0], "name": row[2], "mime": row[3],
                                "bytes": row[13]} for row in data[0]]
    (PACK / "release-inventory.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))
    commit = "356ea5cedd41e04c28703a1a6ca30b3733d3af1d"
    git = ["git", "-c", "safe.directory=" + UPSTREAM.as_posix()]
    tracked = subprocess.check_output(git + ["ls-tree", "-r", "--name-only", commit], cwd=UPSTREAM).decode().splitlines()
    freeze = []
    diff = ""
    for name in tracked:
        if not (name.startswith("unimol/") and name.endswith(".py")) and name != "test.sh":
            continue
        original = subprocess.check_output(git + ["show", commit + ":" + name], cwd=UPSTREAM).decode()
        modified = original
        if name == "unimol/tasks/drugclip.py":
            modified = original.replace('def _topk_indices(', DUMP + 'def _topk_indices(', 1)
            tree = ast.parse(modified)
            insertions = []
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name in ("test_dude_target", "test_pcba_target"):
                    calculation = next(n for n in ast.walk(node) if isinstance(n, ast.Assign)
                        and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name)
                        and n.value.func.id == "cal_metrics")
                    benchmark, target = ("DUD-E", "target") if node.name == "test_dude_target" else ("LIT-PCBA", "name")
                    insertions.append((calculation.end_lineno,
                        f'        _dump_bindclip_target("{benchmark}", {target}, labels, res_single, auc, bedroc, ef_list)\n'))
            lines = modified.splitlines(keepends=True)
            for index, addition in sorted(insertions, reverse=True):
                lines.insert(index, addition)
            modified = "".join(lines)
            ast.parse(modified)
            diff = "".join(difflib.unified_diff(original.splitlines(True), modified.splitlines(True),
                fromfile="a/" + name, tofile="b/" + name))
            candidate = CACHE / "patched" / name
            candidate.parent.mkdir(parents=True, exist_ok=True)
            candidate.write_bytes(modified.encode())
        freeze.append(hashlib.sha256(modified.encode()).hexdigest() + "  " + name)
    (SUB / "code" / "changes.diff").write_bytes(diff.encode())
    # This is a preparation candidate, copied into code/frozen.sha256 only at A1.
    (PACK / "evaluation.sha256").write_bytes(("\n".join(freeze) + "\n").encode())
    (PACK / "changes.diff").write_bytes(diff.encode())
    print(f"Prepared print-only patch; {len(freeze)} frozen-file candidates.")


if __name__ == "__main__":
    main()
