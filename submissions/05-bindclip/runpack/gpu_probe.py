import json
import unimol
import torch
import rdkit
import torch_geometric
from torch_scatter import scatter_sum
from torch_cluster import knn_graph

print(torch.__version__)
print(torch.version.cuda)
print(torch.cuda.is_available())
assert torch.__version__.split("+")[0] == "2.0.1", "Incorrect torch pin"
assert torch.version.cuda == "11.8", "Incorrect CUDA runtime"
assert rdkit.__version__ == "2022.09.5", "Do not reprocess released LMDBs with another RDKit"
assert torch.cuda.is_available(), "CUDA unavailable"
assert torch.cuda.device_count() == 1, "Exactly one GPU must be visible"
source = torch.tensor([1., 2.], device="cuda")
index = torch.tensor([0, 0], device="cuda")
assert scatter_sum(source, index).item() == 3., "PyG CUDA extension failed"
assert knn_graph(torch.arange(12, device="cuda", dtype=torch.float32).reshape(4, 3), k=2).shape == (2, 8), "PyG cluster CUDA extension failed"
print(json.dumps({"python": __import__("platform").python_version(),
    "torch": torch.__version__, "cuda": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(0) + f"; {torch.cuda.get_device_properties(0).total_memory / 2**30:.2f} GiB",
    "memory_gib": torch.cuda.get_device_properties(0).total_memory / 2**30,
    "rdkit": rdkit.__version__, "pyg": torch_geometric.__version__}))
