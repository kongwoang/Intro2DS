
import json, os, sys, torch

ref, new, out = sys.argv[1:4]


def same(a, b):
    if torch.is_tensor(a) or torch.is_tensor(b):
        return torch.is_tensor(a) and torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def max_diff(a, b):
    m = 0.0
    for k in a:
        x, y = a[k], b.get(k)
        if isinstance(x, dict) and isinstance(y, dict):
            m = max(m, max_diff(x, y))
        elif torch.is_tensor(x) and torch.is_tensor(y) and x.shape == y.shape and x.is_floating_point():
            m = max(m, (x - y).abs().max().item() if x.numel() else 0.0)
    return m


ref_names = sorted(f for f in os.listdir(ref) if f.endswith(".pt"))
new_names = sorted(f for f in os.listdir(new) if f.endswith(".pt"))
rep = {"reference_graphs": len(ref_names), "patched_graphs": len(new_names), "same_file_names": ref_names == new_names,
       "byte_identical": 0, "content_equal_bytes_differ": 0, "content_differs": [], "max_abs_float_diff": 0.0}
for name in sorted(set(ref_names) & set(new_names)):
    pa, pb = os.path.join(ref, name), os.path.join(new, name)
    if open(pa, "rb").read() == open(pb, "rb").read():
        rep["byte_identical"] += 1
        continue
    ga, gb = torch.load(pa, weights_only=False).to_dict(), torch.load(pb, weights_only=False).to_dict()
    if same(ga, gb):
        rep["content_equal_bytes_differ"] += 1
    else:
        rep["content_differs"].append(name)
        rep["max_abs_float_diff"] = max(rep["max_abs_float_diff"], max_diff(ga, gb))
rep["compared"] = len(set(ref_names) & set(new_names))
json.dump(rep, open(out, "w"), indent=1)
print(json.dumps({k: (v if k != "content_differs" else len(v)) for k, v in rep.items()}, indent=1))
