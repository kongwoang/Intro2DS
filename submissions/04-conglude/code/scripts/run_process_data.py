
"""Run ConGLUDe's process_data.py unchanged, with a different joblib worker count.

process_data.py passes NUM_WORKERS = 64 to PDBGraphProcessor, and constructs LigandProcessor with its
default of 64. Both are joblib n_jobs: results come back in input order, so the count changes speed and
memory, not output. This wrapper overrides the num_workers argument of both classes, then runs the
script as __main__ with the remaining arguments.

    python run_process_data.py <n_workers> --dataset_name SB_train_val
"""
import os
import runpy
import sys

sys.path.insert(0, os.getcwd())   # the ConGLUDe repo, as for `python process_data.py`
import conglude.utils.data_processing as dp

n_workers = int(sys.argv[1])
for cls in (dp.PDBGraphProcessor, dp.LigandProcessor):
    orig = cls.__init__

    def __init__(self, *args, _orig=orig, **kwargs):
        kwargs["num_workers"] = n_workers
        _orig(self, *args, **kwargs)

    cls.__init__ = __init__
print(f"process_data.py with num_workers={n_workers} (shipped: 64)", flush=True)
sys.argv = ["process_data.py"] + sys.argv[2:]
runpy.run_path("process_data.py", run_name="__main__")
