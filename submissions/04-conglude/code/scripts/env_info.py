
import json, platform, subprocess, sys
from importlib import metadata
import torch
info = {
    "python": platform.python_version(),
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
    "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip(),
}
for dist in ["torch-geometric", "torch-scatter", "pytorch-lightning", "numpy", "scipy", "pandas",
             "scikit-learn", "hydra-core", "transformers", "fair-esm", "lmdb", "wandb", "ConGLUDe"]:
    try:
        info[dist] = metadata.version(dist)
    except Exception as e:
        info[dist] = "not found: " + repr(e)
try:
    import rdkit
    info["rdkit"] = rdkit.__version__
except Exception as e:
    info["rdkit"] = "import failed: " + repr(e)
print(json.dumps(info, indent=1))
json.dump(info, open(sys.argv[1], "w"), indent=1)
