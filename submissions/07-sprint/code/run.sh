#!/bin/bash
# Every command you ran, in order, verbatim. No placeholders, no "see above".
# Someone else must be able to paste this and get your result.
set -euo pipefail

# Run on Google Colab (T4 runtime) from the notebook sprint_A1_env.ipynb; each block below is one
# notebook cell with the leading "!" / "%" removed. Outputs go to Google Drive, mounted first with
#   from google.colab import drive; drive.mount('/content/drive')
OUT=/content/drive/MyDrive/sprint

# ---- A1: environment ----------------------------------------------------------------------
mkdir -p $OUT/a1
date > $OUT/marker.txt
nvidia-smi > $OUT/a1/nvidia-smi.txt
free -h > $OUT/a1/machine.txt ; df -h /content >> $OUT/a1/machine.txt ; cat /etc/os-release >> $OUT/a1/machine.txt

# Colab ships Python 3.13; upstream pins torch==2.4.1 and scikit_learn==1.2.2, which need 3.11 or older.
# uv only fetches the interpreter; the environment itself is a plain venv.
pip install -q uv
uv python install 3.11
$(uv python find 3.11) -m venv /content/venv
/content/venv/bin/python --version

cd /content
git clone -q https://github.com/abhinadduri/panspecies-dti.git
cd /content/panspecies-dti
git checkout -q ce5bc698fcedba5b37cbaf60f876a88ea4cdb051
git rev-parse HEAD

/content/venv/bin/pip install -q --upgrade pip
/content/venv/bin/pip install -e /content/panspecies-dti > $OUT/a1/pip_install.log 2>&1
/content/venv/bin/pip freeze > $OUT/a1/requirements.txt

# import_test.py is committed as A1_env/import_test.py
cd /content/panspecies-dti && /content/venv/bin/python $OUT/a1/import_test.py > $OUT/a1/import_test.txt 2>&1
/content/venv/bin/ultrafast-train --help > $OUT/a1/ultrafast_train_help.txt 2>&1

cd /content
wget -q https://github.com/soedinglab/MMseqs2/releases/download/18-8cc5c/mmseqs-linux-avx2.tar.gz
tar xzf mmseqs-linux-avx2.tar.gz
ln -sf /content/mmseqs/bin/mmseqs /usr/local/bin/mmseqs
mmseqs version > $OUT/a1/mmseqs_version.txt 2>&1

# frozen.sha256, generated once here and committed as code/frozen.sha256
cd /content/panspecies-dti
git status --porcelain
mkdir -p $OUT/code
sha256sum ultrafast/__init__.py ultrafast/callbacks.py ultrafast/utils.py ultrafast/featurizers.py ultrafast/saprot_utils.py ultrafast/datamodules.py ultrafast/tdc_utils.py ultrafast/model.py ultrafast/modules.py ultrafast/contrastive_loss.py ultrafast/train.py targets.txt data/download_pcba.sh configs/saprot_agg_config.yaml > $OUT/code/frozen.sha256

# MERGED corpus, with upstream's own script (gdown from the venv)
cd /content/panspecies-dti/data/MERGED/huge_data
PATH=/content/venv/bin:$PATH bash download.sh > $OUT/a1/merged_download.log 2>&1

# source check. $OUT/intro2ds holds tools/ and splits/ copied from Intro2DS at commit
# dce0521f46f2d70b9bb2aeaee4c075fa4d0e0967
cd /content
/content/venv/bin/python $OUT/intro2ds/tools/apply_variant.py --check-source $OUT/intro2ds/splits/specs/sprint_merged_ligandish/sprint_merged_ligandish__merged_pos_uniq_train_rand.tsv.json.gz /content/panspecies-dti/data/MERGED/huge_data/merged_pos_uniq_train_rand.tsv > $OUT/a1/check_source_pos.txt 2>&1
# the same check on the 64.4M-row negative file is OOM-killed (exit 137) on 12 GiB RAM:
#   apply_variant.py --check-source ...merged_neg_uniq_train_rand.tsv.json.gz .../merged_neg_uniq_train_rand.tsv
# so the negative file is verified with the streaming audit tool instead
/content/venv/bin/python $OUT/intro2ds/tools/verify_spec.py $OUT/intro2ds/tools $OUT/intro2ds/splits/specs/sprint_merged_ligandish/sprint_merged_ligandish__merged_neg_uniq_train_rand.tsv.json.gz /content/panspecies-dti/data/MERGED/huge_data/merged_neg_uniq_train_rand.tsv --stream-tsv > $OUT/a1/verify_spec_neg.json 2>&1

# ---- A2: score the released checkpoint ----------------------------------------------------

# ---- A3: smoke train (1 epoch, small subset) ----------------------------------------------

# ---- B: full retrain on the released training data ----------------------------------------

# ---- C: retrain on each supplied variant --------------------------------------------------
