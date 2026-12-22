# 04-conglude — checkpoint A3 package

> **The training steps in this package have never completed anywhere.** The smoke train and the full epoch have not run to completion on any machine: Kaggle ran out of disk before reaching them, and on an RTX A5000 the shipped config OOMed at 23.43 GiB of 23.55 (batch 2 of 20). Every step up to and including SB processing has executed. **A 24 GB card is not enough**; see *GPU memory* below. The steps before training — environment from the lockfile, `--check-source`, the frozen check and the patch, SB processing, the LB regeneration — are what this package is known to do.

## GPU memory

The peak is set by the largest complex in a batch, not by a fixed footprint: across three attempts the run died at different batches and in different layers of `vnegnn`. Some batches fit, some do not.

The batch size is **not** reduced to make it fit. `SB_virtual_screening_loss`, `protein_loss` and `pocket_ranking_loss` are `InfoNCELoss`, a cross-entropy over the batch's own similarity matrix — in-batch negatives. The paper states the recipe in those terms: *"a batch size of 64 on structure-based data, resulting in 63 negative ligands per protein and vice versa through in-batch negative sampling"* (App. D). Gradient accumulation does not restore those negatives: each micro-batch takes its softmax over its own ligands only, so eight micro-batches of 8 give 7 negatives each, not 63. The resulting gradient is not the gradient of a batch of 64. Lowering `SB_train.batch_size` also changes `p_LB` in `PLDataModule.train_dataloader`, and with it the SB/LB mixing and the 498 batches per epoch.

So this package runs the shipped batch sizes and needs a card that holds them. Each training run records the peak GPU memory it reached (`out/A3_smoke/vram_<run>.csv`, and `peak_gpu_memory_used_mib` in `out/A3_smoke/train_runs.json`), so the requirement is measured rather than guessed.


Runs the rest of checkpoint A for ConGLUDe: SB processing (once, with the approved streaming patch), a smoke train, a checkpoint load-back and a resume test, the LB `processed/` regeneration for the arm `released`, and one full training epoch on the full corpus. A1 and A2 ran on Kaggle; their output is in `prev_out/` and is reused, not redone.

## What the machine needs

- Linux x86_64, one NVIDIA GPU with a driver for CUDA 12.x, and **more than 24 GB of VRAM** (see *GPU memory*; an A100 80 GB is the card this was planned around). The environment pins `torch 2.7.0+cu128`.
- About 300 GB free under this folder, and 24 GB of RAM or more. `work/` holds the env, the repository and the data: the processed SB tree is **156 GB** (measured), plus two copies of LB `processed/` at 26 GB each while the regeneration runs, the raw data and the caches. To put it elsewhere, change `WORK` in the config cell.
- Roughly 20 GB of downloads: the 7.86 GB LB archive, 1.4 GB of benchmarks, 23,553 RCSB structures, and the conda/pip packages.
- Expect about 8 to 11 hours end to end on one GPU, most of it CPU- and network-bound (see the timing table at the end).
- Outbound internet to github.com, zenodo.org, files.rcsb.org, conda.anaconda.org, pypi.org, download.pytorch.org, data.pyg.org and dl.fbaipublicfiles.com (the ESM-2 weights).
- A Python ≥ 3.9 to run the notebook itself, with `papermill`, `requests` and `pandas`. The model runs in its own conda env, which the notebook builds under `work/`.

## Run

On a box you rent yourself, the driver script does the preflight (tools, GPU, VRAM, disk, RAM, `prev_out/`), builds a venv for the notebook's own kernel, and runs it:

```bash
tmux new -s a3                      # a dropped SSH session then does not kill the run
cd conglude_A3_package
bash run_on_rented_box.sh 0         # the argument is GPU_INDEX
```

Or call papermill directly, which is what the operator does:

```bash
papermill run_a3.ipynb run_a3.executed.ipynb -p GPU_INDEX 0 --log-output
```

`GPU_INDEX` is the only parameter that usually needs changing; every path is in the first code cell, and nowhere else. On a box with many cores, raise `PROCESS_WORKERS` (8 in the config cell) before starting: SB parsing took 3 h 15 m at 8 workers on a 32-core machine.

**Re-running after a failure:** run the same command again. `work/` and `out/` are kept, so finished steps are skipped or only verified:

- the env is re-checked against the lockfile;
- the SB and LB trees are re-hashed and compared with their manifests;
- train runs that already finished are not repeated.

## What it does, and where it stops

Each step stops the run with a reason when it fails. It never continues on a bad state.

| step | stops if |
|---|---|
| env from `prev_out/A1_env` (conda explicit list + pip pins), compared with the lockfile | any package or version differs (report: `out/sessions/env_vs_lockfile.json`) |
| GPU check: `CUDA_VISIBLE_DEVICES=GPU_INDEX`, exactly one GPU visible | CUDA unavailable, or more than one GPU visible (Lightning would switch to DDP) |
| LB download, md5, `apply_variant.py --check-source` | the released LB data differs from the one the variants were built from |
| `frozen.sha256` check on the pinned commit, then the streaming patch | anything other than `data_processing.py` differs after the patch |
| SB: fetch RCSB files, process once, sha256 manifest | processing fails; on a re-run, if the tree no longer matches its manifest |
| smoke train, load-back, resume (`logger=null seed=0`, shipped config) | a run fails, or a checkpoint does not load |
| LB `processed/` regenerated for arm `released`, manifest | regeneration fails |
| one full epoch | the run fails |

The streaming patch's equivalence (570/570 graphs byte-identical against the shipped code) was established on Kaggle and is read from `prev_out/`. It is not repeated.

## Send back

- the folder `out/` (small: logs, manifests, timings, cost inputs, draft summaries; no data);
- `run_a3.executed.ipynb`.

The numbers that matter most are in:

- `out/timings.json`: the wall clock of every step, with the GPU index and an `nvidia-smi` snapshot of that GPU (load and other processes) taken when the step ended, so contention is visible;
- `out/A3_smoke/cost_inputs.json`: the per-epoch wall clock, and GPU-hours per arm for 51 / 200 / 350 / 500 epochs.

## Reference timings on a Kaggle T4 (for comparison)

| step | T4 |
|---|---|
| LB download (Zenodo) | 38–45 min |
| SB RCSB fetch (23,553 ids, 32 threads) | 11–13 min |
| SB parse (8 workers) | 50–56 min |
| SB ESM-2 + graphs (streaming) | ~8 complexes/s, ~1.5 h for 43,298 (extrapolated) |
| A2 eval, DUD-E + LIT-PCBA | 0.16 GPU-h (0.14 ms/molecule) |

Measured on the operator's RTX A5000 (32 cores) in the interrupted run, for comparison: LB download 1 h 49 m, SB RCSB fetch 9 m 57 s, SB parse + ESM-2 + graphs 3 h 15 m at `PROCESS_WORKERS=8`, SB processed tree **156 GB**, hashing it 16 m 27 s, env from the lockfile 2 m 7 s (conda) + 9 m 55 s (pip). `PROCESS_WORKERS` is the obvious thing to raise on a 32-core box; it is in the config cell.

One number from that run is already final and is used in the estimate: **498 training batches per epoch** (SB_train 24,818 groups at batch 64, LB_train 1,745 at batch 16; validation 7 + 3 batches).
