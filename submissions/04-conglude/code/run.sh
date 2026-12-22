#!/bin/bash
# Commands run for checkpoint A, in order, verbatim, as executed by the Kaggle notebook
# (conglude_checkpointA_kaggle.ipynb), with exit code and seconds after each. Paths are the Kaggle VM's.
# Helper scripts the notebook wrote inline are in code/scripts/ and copied into place here.
# tools/apply_variant.py and splits/specs/conglude_ligandish_matched/... are Intro2DS @ 21a9b40, byte-identical
# (sha256 checked by the notebook); /kaggle/temp/intro2ds_tools/ holds those two files.
# A3 continues in the run package (conglude_A3_package), executed by the operator.
# Every command the Kaggle notebook ran, in order, verbatim, with exit code and seconds.
# Every command ran with: WANDB_MODE=disabled PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1 CUDA_VISIBLE_DEVICES=0 MPLBACKEND=Agg, PYTHONPATH unset
# Commands marked '(conda env: conglude)' ran after: source /kaggle/temp/miniforge3/etc/profile.d/conda.sh && conda activate conglude && export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:/usr/local/nvidia/lib64:/usr/local/cuda/lib64:/usr/local/cuda/lib64:/usr/local/nvidia/lib64:/usr/local/nvidia/lib"

# NOTE: new Kaggle session 2026-10-27_08-37-11; previous output: None; GPU = Tesla T4, 15360 MiB
# Tesla T4, 15360 MiB; driver CUDA 13.0; wheel tag = cu128

# [2026-10-27T08:37:12] step=install_miniforge cwd=/kaggle/temp
wget -q -O /kaggle/temp/Miniforge3.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh && bash /kaggle/temp/Miniforge3.sh -b -p /kaggle/temp/miniforge3 && /kaggle/temp/miniforge3/bin/conda --version
# exit=0 seconds=9.3

# [2026-10-27T08:37:21] step=git_clone cwd=/kaggle/temp
git clone https://github.com/ml-jku/conglude.git /kaggle/temp/conglude
# exit=0 seconds=3.2

# [2026-10-27T08:37:24] step=- cwd=/kaggle/temp/conglude
git checkout 4cf11a135f67f1907c546749f10c93a5448516ab
# exit=0 seconds=0.1

# [2026-10-27T08:37:24] step=setup_env cwd=/kaggle/temp/conglude
export PATH=/kaggle/temp/miniforge3/bin:$PATH && bash setup_env.sh cu128
# exit=0 seconds=253.5

cp code/scripts/env_info.py /kaggle/temp/scripts/env_info.py

# [2026-10-27T08:41:38] step=- cwd=/kaggle/temp/conglude
nvidia-smi > /kaggle/working/out/A1_env/nvidia-smi.txt
# exit=0 seconds=0.4

# [2026-10-27T08:41:38] step=- cwd=/kaggle/temp/conglude (conda env: conglude)
conda env export > /kaggle/working/out/A1_env/environment.yml
# exit=0 seconds=3.7

# [2026-10-27T08:41:42] step=- cwd=/kaggle/temp/conglude (conda env: conglude)
conda list --explicit > /kaggle/working/out/A1_env/conda_explicit.txt
# exit=0 seconds=1.4

# [2026-10-27T08:41:43] step=- cwd=/kaggle/temp/conglude (conda env: conglude)
pip freeze > /kaggle/working/out/A1_env/requirements.txt
# exit=0 seconds=0.8

# [2026-10-27T08:41:44] step=- cwd=/kaggle/temp/conglude (conda env: conglude)
python code/scripts/import_test.py > /kaggle/working/out/A1_env/import_test.txt 2>&1
# exit=0 seconds=8.2

# [2026-10-27T08:41:52] step=- cwd=/kaggle/temp/conglude (conda env: conglude)
python /kaggle/temp/scripts/env_info.py /kaggle/working/out/A1_env/env_info.json
# exit=0 seconds=2.7

# [2026-10-27T08:41:59] step=- cwd=/kaggle/temp/conglude
sed -i -e '/^    - default_vs: default_vs$/d' -e 's/^    # - litpcba: litpcba$/    - litpcba: litpcba/' -e 's/^    # - dude: dude$/    - dude: dude/' configs/datamodule/test_datasets/test_datasets.yaml
# exit=0 seconds=0.0

# [2026-10-27T08:41:59] step=- cwd=/kaggle/temp/conglude
git diff > /kaggle/working/out/code/changes.diff
# exit=0 seconds=0.0

# [2026-10-27T08:41:59] step=- cwd=/kaggle/temp/conglude
sha256sum eval.py download_data.py conglude/model.py conglude/datamodule.py conglude/utils/metrics.py conglude/utils/data_processing.py conglude/utils/collate_functions.py conglude/utils/graph.py configs/eval.yaml configs/model/conglude.yaml configs/datamodule/eval.yaml configs/datamodule/test_datasets/test_datasets.yaml configs/datamodule/test_datasets/dude/dude.yaml configs/datamodule/test_datasets/litpcba/litpcba.yaml checkpoints/best_model/ligand_encoder.pth checkpoints/best_model/ligand_encoder_config.json checkpoints/best_model/pocket_encoder.pth checkpoints/best_model/pocket_encoder_config.json checkpoints/best_model/protein_encoder.pth checkpoints/best_model/protein_encoder_config.json checkpoints/best_model/vnegnn.pth checkpoints/best_model/vnegnn_config.json > /kaggle/working/out/code/frozen.sha256
# exit=0 seconds=0.0

cp code/scripts/extract_zip.py /kaggle/temp/scripts/extract_zip.py

# [2026-10-27T08:41:59] step=download_LB_train_val cwd=/kaggle/temp/conglude
mkdir -p /kaggle/temp/zips && wget -c -nv -O /kaggle/temp/zips/LB_train_val.zip 'https://zenodo.org/api/records/20354834/files/LB_train_val.zip/content'
# exit=0 seconds=2312.8

# [2026-10-27T09:20:32] step=md5_LB_train_val cwd=/kaggle/temp/conglude
md5sum /kaggle/temp/zips/LB_train_val.zip > /kaggle/working/out/A1_env/md5_LB_train_val.txt
# exit=0 seconds=15.1

# [2026-10-27T09:20:47] step=extract_LB_train_val cwd=/kaggle/temp/conglude (conda env: conglude)
python /kaggle/temp/scripts/extract_zip.py /kaggle/temp/zips/LB_train_val.zip /kaggle/temp/conglude/data/datasets/train_val_datasets/LB_train_val LB_train_val
# exit=0 seconds=200.4

# [2026-10-27T09:24:08] step=- cwd=/kaggle/temp/conglude
rm /kaggle/temp/zips/LB_train_val.zip
# exit=0 seconds=1.1

# [2026-10-27T09:24:09] step=check_source_LB cwd=/kaggle/temp/conglude (conda env: conglude)
python /kaggle/temp/intro2ds_tools/apply_variant.py --check-source /kaggle/temp/intro2ds_tools/conglude_ligandish_matched.json.gz /kaggle/temp/conglude/data/datasets/train_val_datasets/LB_train_val/raw/smiles_files
# exit=0 seconds=48.4

# [2026-10-27T09:24:57] step=download_vs cwd=/kaggle/temp/conglude (conda env: conglude)
python download_data.py --dataset_name vs
# exit=0 seconds=658.0

# [2026-10-27T09:35:55] step=- cwd=/kaggle/temp/conglude
sha256sum checkpoints/best_model/* > /kaggle/working/out/A2_reproduce/checkpoint_sha256.txt
# exit=0 seconds=0.1

# [2026-10-27T09:35:55] step=- cwd=/kaggle/temp/conglude
grep -n 'CalcBEDROC' conglude/utils/metrics.py > /kaggle/working/out/A2_reproduce/bedroc_alpha.txt
# exit=0 seconds=0.0

# [2026-10-27T09:35:56] step=A2_eval cwd=/kaggle/temp/conglude (conda env: conglude)
python eval.py
# exit=0 seconds=574.2

# [2026-10-27T09:45:30] step=- cwd=/kaggle/temp/conglude
find /kaggle/temp/conglude -path /kaggle/temp/conglude/.git -prune -o -newermt '@1793093756' -type f -printf '%s %p\n' > /kaggle/working/out/A2_reproduce/files_written_by_eval.txt
# exit=0 seconds=0.5

cp code/scripts/make_per_target.py /kaggle/temp/scripts/make_per_target.py

# [2026-10-27T09:45:33] step=- cwd=/kaggle/temp/conglude
python /kaggle/temp/scripts/make_per_target.py /kaggle/working/out/A2_reproduce/raw_results/results/dude/2026-10-27_09-45/metrics/metrics.csv /kaggle/temp/conglude/data/datasets/test_datasets/dude/raw/smiles_files /kaggle/working/out/A2_reproduce/per_target_dude.csv
# exit=0 seconds=1.3

# [2026-10-27T09:45:34] step=- cwd=/kaggle/temp/conglude
python /kaggle/temp/scripts/make_per_target.py /kaggle/working/out/A2_reproduce/raw_results/results/litpcba/2026-10-27_09-45/metrics/metrics.csv /kaggle/temp/conglude/data/datasets/test_datasets/litpcba/raw/smiles_files /kaggle/working/out/A2_reproduce/per_target_litpcba.csv
# exit=3 seconds=0.1

# [2026-10-27T09:45:34] step=download_SB_train_val cwd=/kaggle/temp/conglude
mkdir -p /kaggle/temp/zips && wget -c -nv -O /kaggle/temp/zips/SB_train_val.zip 'https://zenodo.org/api/records/20354834/files/SB_train_val.zip/content'
# exit=0 seconds=1.5

# [2026-10-27T09:45:36] step=md5_SB_train_val cwd=/kaggle/temp/conglude
md5sum /kaggle/temp/zips/SB_train_val.zip > /kaggle/working/out/A3_smoke/md5_SB_train_val.txt
# exit=0 seconds=0.0

# [2026-10-27T09:45:36] step=extract_SB_train_val cwd=/kaggle/temp/conglude (conda env: conglude)
python /kaggle/temp/scripts/extract_zip.py /kaggle/temp/zips/SB_train_val.zip /kaggle/temp/conglude/data/datasets/train_val_datasets/SB_train_val SB_train_val
# exit=0 seconds=0.6

# [2026-10-27T09:45:37] step=- cwd=/kaggle/temp/conglude
rm /kaggle/temp/zips/SB_train_val.zip
# exit=0 seconds=0.0

# [2026-10-27T09:45:37] step=- cwd=/kaggle/temp/conglude
du -sh /kaggle/temp/conglude/data/datasets/train_val_datasets/LB_train_val/* /kaggle/temp/conglude/data/datasets/train_val_datasets/SB_train_val/* > /kaggle/working/out/A3_smoke/train_data_sizes.txt
# exit=0 seconds=0.1

cp code/scripts/manifest.py /kaggle/temp/scripts/manifest.py

cp code/scripts/run_process_data.py /kaggle/temp/scripts/run_process_data.py

cp code/scripts/prefetch_pdbs.py /kaggle/temp/scripts/prefetch_pdbs.py

# [2026-10-27T09:45:37] step=- cwd=/kaggle/temp/conglude
ls -la /kaggle/temp/conglude/data/datasets/train_val_datasets/SB_train_val > /kaggle/working/out/A3_smoke/SB_before_processing.txt
# exit=0 seconds=0.0

# [2026-10-27T09:45:37] step=prefetch_SB_pdbs cwd=/kaggle/temp/conglude (conda env: conglude)
python /kaggle/temp/scripts/prefetch_pdbs.py /kaggle/temp/conglude/data/datasets/train_val_datasets/SB_train_val/info/protein_ids.txt data/pdb_files 32 /kaggle/working/out/A3_smoke/SB_pdb_fetch.tsv
# exit=0 seconds=774.4

# [2026-10-27T09:58:31] step=process_SB_train_val cwd=/kaggle/temp/conglude (conda env: conglude)
python /kaggle/temp/scripts/run_process_data.py 8 --dataset_name SB_train_val
# exit=-9 seconds=4086.8

# NOTE: new Kaggle session 2026-10-28_08-33-23; previous output: /kaggle/input/notebooks/nguyenvangiabach/intro2ds/out; GPU = Tesla T4, 15360 MiB
# Tesla T4, 15360 MiB; driver CUDA 13.0; wheel tag = cu128

# [2026-10-28T08:33:24] step=install_miniforge cwd=/kaggle/temp
wget -q -O /kaggle/temp/Miniforge3.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh && bash /kaggle/temp/Miniforge3.sh -b -p /kaggle/temp/miniforge3 && /kaggle/temp/miniforge3/bin/conda --version
# exit=0 seconds=9.5

# [2026-10-28T08:33:34] step=git_clone cwd=/kaggle/temp
git clone https://github.com/ml-jku/conglude.git /kaggle/temp/conglude
# exit=0 seconds=1.8

# [2026-10-28T08:33:35] step=- cwd=/kaggle/temp/conglude
git checkout 4cf11a135f67f1907c546749f10c93a5448516ab
# exit=0 seconds=0.1

# [2026-10-28T08:33:36] step=setup_env cwd=/kaggle/temp/conglude
export PATH=/kaggle/temp/miniforge3/bin:$PATH && bash setup_env.sh cu128
# exit=0 seconds=220.3

cp code/scripts/env_info.py /kaggle/temp/scripts/env_info.py

# [2026-10-28T08:37:16] step=- cwd=/kaggle/temp/conglude (conda env: conglude)
python /kaggle/temp/scripts/env_info.py /kaggle/working/out/sessions/2026-10-28_08-33-23_env_info.json
# exit=0 seconds=2.4

# [2026-10-28T08:37:21] step=- cwd=/kaggle/temp/conglude
sed -i -e '/^    - default_vs: default_vs$/d' -e 's/^    # - litpcba: litpcba$/    - litpcba: litpcba/' -e 's/^    # - dude: dude$/    - dude: dude/' configs/datamodule/test_datasets/test_datasets.yaml
# exit=0 seconds=0.0

# [2026-10-28T08:37:21] step=- cwd=/kaggle/temp/conglude
sha256sum -c /kaggle/working/out/code/frozen.sha256
# exit=0 seconds=0.0

# [2026-10-28T08:37:21] step=- cwd=/kaggle/temp/conglude
git apply --check /kaggle/working/out/code/streaming_data_processing.patch && git apply /kaggle/working/out/code/streaming_data_processing.patch
# exit=0 seconds=0.0

# [2026-10-28T08:37:21] step=- cwd=/kaggle/temp/conglude
sha256sum -c /kaggle/working/out/code/frozen.sha256 > /kaggle/working/out/code/frozen_check_after_patch.txt 2>&1
# exit=1 seconds=0.0

# [2026-10-28T08:37:21] step=- cwd=/kaggle/temp/conglude
git diff > /kaggle/working/out/code/changes.diff
# exit=0 seconds=0.0

cp code/scripts/extract_zip.py /kaggle/temp/scripts/extract_zip.py

# [2026-10-28T08:37:22] step=download_LB_train_val cwd=/kaggle/temp/conglude
mkdir -p /kaggle/temp/zips && wget -c -nv -O /kaggle/temp/zips/LB_train_val.zip 'https://zenodo.org/api/records/20354834/files/LB_train_val.zip/content'
# exit=0 seconds=2268.3

# [2026-10-28T09:15:10] step=md5_LB_train_val cwd=/kaggle/temp/conglude
md5sum /kaggle/temp/zips/LB_train_val.zip > /kaggle/working/out/A1_env/md5_LB_train_val.txt
# exit=0 seconds=13.9

# [2026-10-28T09:15:24] step=extract_LB_train_val cwd=/kaggle/temp/conglude (conda env: conglude)
python /kaggle/temp/scripts/extract_zip.py /kaggle/temp/zips/LB_train_val.zip /kaggle/temp/conglude/data/datasets/train_val_datasets/LB_train_val LB_train_val
# exit=0 seconds=190.9

# [2026-10-28T09:18:35] step=- cwd=/kaggle/temp/conglude
rm /kaggle/temp/zips/LB_train_val.zip
# exit=0 seconds=1.0

# [2026-10-28T09:18:36] step=download_vs cwd=/kaggle/temp/conglude (conda env: conglude)
python download_data.py --dataset_name vs
# exit=0 seconds=513.5

# [2026-10-28T09:27:10] step=- cwd=/kaggle/temp/conglude
sha256sum checkpoints/best_model/* > /kaggle/working/out/A2_reproduce/checkpoint_sha256.txt
# exit=0 seconds=5.8

# [2026-10-28T09:27:16] step=- cwd=/kaggle/temp/conglude
grep -n 'CalcBEDROC' conglude/utils/metrics.py > /kaggle/working/out/A2_reproduce/bedroc_alpha.txt
# exit=0 seconds=0.0

cp code/scripts/make_per_target.v2.py /kaggle/temp/scripts/make_per_target.py

# [2026-10-28T09:27:18] step=- cwd=/kaggle/temp/conglude
python /kaggle/temp/scripts/make_per_target.py /kaggle/working/out/A2_reproduce/raw_results/results/dude/2026-10-27_09-45/metrics/metrics.csv /kaggle/temp/conglude/data/datasets/test_datasets/dude/raw/smiles_files /kaggle/working/out/A2_reproduce/per_target_dude.csv
# exit=0 seconds=0.5

# [2026-10-28T09:27:18] step=- cwd=/kaggle/temp/conglude
python /kaggle/temp/scripts/make_per_target.py /kaggle/working/out/A2_reproduce/raw_results/results/litpcba/2026-10-27_09-45/metrics/metrics.csv /kaggle/temp/conglude/data/datasets/test_datasets/litpcba/raw/smiles_files /kaggle/working/out/A2_reproduce/per_target_litpcba.csv /kaggle/temp/conglude/data/datasets/test_datasets/litpcba/info/target2pdb.json
# exit=0 seconds=0.5

# [2026-10-28T09:27:19] step=download_SB_train_val cwd=/kaggle/temp/conglude
mkdir -p /kaggle/temp/zips && wget -c -nv -O /kaggle/temp/zips/SB_train_val.zip 'https://zenodo.org/api/records/20354834/files/SB_train_val.zip/content'
# exit=0 seconds=1.1

# [2026-10-28T09:27:20] step=md5_SB_train_val cwd=/kaggle/temp/conglude
md5sum /kaggle/temp/zips/SB_train_val.zip > /kaggle/working/out/A3_smoke/md5_SB_train_val.txt
# exit=0 seconds=0.0

# [2026-10-28T09:27:20] step=extract_SB_train_val cwd=/kaggle/temp/conglude (conda env: conglude)
python /kaggle/temp/scripts/extract_zip.py /kaggle/temp/zips/SB_train_val.zip /kaggle/temp/conglude/data/datasets/train_val_datasets/SB_train_val SB_train_val
# exit=0 seconds=0.4

# [2026-10-28T09:27:21] step=- cwd=/kaggle/temp/conglude
rm /kaggle/temp/zips/SB_train_val.zip
# exit=0 seconds=0.0

# [2026-10-28T09:27:21] step=- cwd=/kaggle/temp/conglude
du -sh /kaggle/temp/conglude/data/datasets/train_val_datasets/LB_train_val/* /kaggle/temp/conglude/data/datasets/train_val_datasets/SB_train_val/* > /kaggle/working/out/A3_smoke/train_data_sizes.txt
# exit=0 seconds=0.1

cp code/scripts/manifest.py /kaggle/temp/scripts/manifest.py

cp code/scripts/run_process_data.v2.py /kaggle/temp/scripts/run_process_data.py

cp code/scripts/prefetch_pdbs.py /kaggle/temp/scripts/prefetch_pdbs.py

# [2026-10-28T09:27:21] step=- cwd=/kaggle/temp/conglude
ls -la /kaggle/temp/conglude/data/datasets/train_val_datasets/SB_train_val > /kaggle/working/out/A3_smoke/SB_before_processing.txt
# exit=0 seconds=0.0

# [2026-10-28T09:27:21] step=prefetch_SB_pdbs cwd=/kaggle/temp/conglude (conda env: conglude)
python /kaggle/temp/scripts/prefetch_pdbs.py /kaggle/temp/conglude/data/datasets/train_val_datasets/SB_train_val/info/protein_ids.txt data/pdb_files 32 /kaggle/working/out/A3_smoke/SB_pdb_fetch.tsv
# exit=0 seconds=673.2

cp code/scripts/compare_graphs.py /kaggle/temp/scripts/compare_graphs.py

# [2026-10-28T09:38:34] step=- cwd=/kaggle/temp/conglude
mkdir -p /kaggle/temp/conglude_pristine && git -C /kaggle/temp/conglude archive 4cf11a135f67f1907c546749f10c93a5448516ab | tar -x -C /kaggle/temp/conglude_pristine
# exit=0 seconds=0.2

# [2026-10-28T09:38:34] step=- cwd=/kaggle/temp/conglude
rm -rf /kaggle/temp/equiv/shipped && mkdir -p /kaggle/temp/equiv/shipped/data/datasets/train_val_datasets/SB_train_val /kaggle/temp/equiv/shipped/data/datasets && cp -r /kaggle/temp/conglude/data/datasets/train_val_datasets/SB_train_val/info /kaggle/temp/equiv/shipped/data/datasets/train_val_datasets/SB_train_val/ && head -n 300 /kaggle/temp/conglude/data/datasets/train_val_datasets/SB_train_val/info/protein_ids.txt > /kaggle/temp/equiv/shipped/data/datasets/train_val_datasets/SB_train_val/info/protein_ids.txt && ln -s /kaggle/temp/conglude/data/pdb_files /kaggle/temp/equiv/shipped/data/pdb_files && ln -s /kaggle/temp/conglude/data/common /kaggle/temp/equiv/shipped/data/common && ln -s /kaggle/temp/conglude/data/datasets/common /kaggle/temp/equiv/shipped/data/datasets/common
# exit=0 seconds=0.0

# [2026-10-28T09:38:34] step=equiv_shipped cwd=/kaggle/temp/equiv/shipped (conda env: conglude)
python /kaggle/temp/scripts/run_process_data.py 8 /kaggle/temp/conglude_pristine --dataset_name SB_train_val
# exit=0 seconds=204.3

# [2026-10-28T09:41:58] step=- cwd=/kaggle/temp/conglude
rm -rf /kaggle/temp/equiv/patched && mkdir -p /kaggle/temp/equiv/patched/data/datasets/train_val_datasets/SB_train_val /kaggle/temp/equiv/patched/data/datasets && cp -r /kaggle/temp/conglude/data/datasets/train_val_datasets/SB_train_val/info /kaggle/temp/equiv/patched/data/datasets/train_val_datasets/SB_train_val/ && head -n 300 /kaggle/temp/conglude/data/datasets/train_val_datasets/SB_train_val/info/protein_ids.txt > /kaggle/temp/equiv/patched/data/datasets/train_val_datasets/SB_train_val/info/protein_ids.txt && ln -s /kaggle/temp/conglude/data/pdb_files /kaggle/temp/equiv/patched/data/pdb_files && ln -s /kaggle/temp/conglude/data/common /kaggle/temp/equiv/patched/data/common && ln -s /kaggle/temp/conglude/data/datasets/common /kaggle/temp/equiv/patched/data/datasets/common
# exit=0 seconds=0.0

# [2026-10-28T09:41:59] step=equiv_patched cwd=/kaggle/temp/equiv/patched (conda env: conglude)
python /kaggle/temp/scripts/run_process_data.py 8 /kaggle/temp/conglude --dataset_name SB_train_val
# exit=0 seconds=172.1

# [2026-10-28T09:44:51] step=- cwd=/kaggle/temp/conglude (conda env: conglude)
python /kaggle/temp/scripts/compare_graphs.py /kaggle/temp/equiv/shipped/data/datasets/train_val_datasets/SB_train_val/processed/graphs/10_neighbors_10.0_cutoff /kaggle/temp/equiv/patched/data/datasets/train_val_datasets/SB_train_val/processed/graphs/10_neighbors_10.0_cutoff /kaggle/working/out/A3_smoke/sb_streaming_equivalence.json
# exit=0 seconds=3.3

# [2026-10-28T09:44:54] step=process_SB_train_val cwd=/kaggle/temp/conglude (conda env: conglude)
python /kaggle/temp/scripts/run_process_data.py 8 /kaggle/temp/conglude --dataset_name SB_train_val
# exit=1 seconds=4235.2
