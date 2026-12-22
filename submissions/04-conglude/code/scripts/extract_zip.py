
# Same layout as download_data.py (extract, then flatten a nested <name>/ folder), but into a
# temporary folder that is renamed only on success, so an interrupted extraction is never mistaken
# for a finished dataset (download_data.py skips any folder that already exists).
import os, shutil, sys, zipfile
zpath, extract_folder, name = sys.argv[1], sys.argv[2], sys.argv[3]
tmp = extract_folder + ".partial"
shutil.rmtree(tmp, ignore_errors=True)
os.makedirs(tmp)
with zipfile.ZipFile(zpath) as z:   # zipfile handles zip64; unzip 6.00 does not
    z.extractall(tmp)
nested = os.path.join(tmp, name)
if os.path.isdir(nested):
    for item in os.listdir(nested):
        shutil.move(os.path.join(nested, item), tmp)
    os.rmdir(nested)
os.rename(tmp, extract_folder)
print("extracted", zpath, "->", extract_folder)
