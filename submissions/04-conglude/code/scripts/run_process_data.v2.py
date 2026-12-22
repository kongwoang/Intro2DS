
"""Run ConGLUDe's process_data.py unchanged, with a different joblib worker count.

process_data.py passes NUM_WORKERS = 64 to PDBGraphProcessor, and constructs LigandProcessor with its
default of 64. Both are joblib n_jobs: results come back in input order, so the count changes speed and
memory, not output. This wrapper overrides the num_workers argument of both classes, then runs the
script as __main__ with the remaining arguments. <repo> is the ConGLUDe source tree whose
process_data.py and conglude package are used; data paths are relative to the working directory,
exactly as when process_data.py is run from the repository root.

    python run_process_data.py <n_workers> <repo> --dataset_name SB_train_val
"""
import os
import runpy
import sys

repo = os.path.abspath(sys.argv[2])
sys.path.insert(0, repo)
import conglude.utils.data_processing as dp
assert os.path.abspath(dp.__file__) == os.path.join(repo, "conglude", "utils", "data_processing.py"), dp.__file__
print("conglude package from", os.path.abspath(dp.__file__), flush=True)

n_workers = int(sys.argv[1])
for cls in (dp.PDBGraphProcessor, dp.LigandProcessor):
    orig = cls.__init__

    def __init__(self, *args, _orig=orig, **kwargs):
        kwargs["num_workers"] = n_workers
        _orig(self, *args, **kwargs)

    cls.__init__ = __init__
print(f"process_data.py with num_workers={n_workers} (shipped: 64)", flush=True)
sys.argv = ["process_data.py"] + sys.argv[3:]
runpy.run_path(os.path.join(repo, "process_data.py"), run_name="__main__")
