
import hashlib, os, sys
root, out = sys.argv[1], sys.argv[2]
with open(out, "w") as f:
    for d, _, files in sorted(os.walk(root)):
        for name in sorted(files):
            p = os.path.join(d, name)
            h = hashlib.sha256()
            with open(p, "rb") as g:
                for b in iter(lambda: g.read(1 << 22), b""):
                    h.update(b)
            f.write(f"{h.hexdigest()}  {os.path.getsize(p)}  {os.path.relpath(p, root)}\n")
