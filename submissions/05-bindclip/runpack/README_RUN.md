# BindCLIP on Vast.ai

This package prepares checkpoint A and stops for review. It does not rent a
machine, post issues/comments, open PRs, or start B/C automatically.

## Before renting

Recommended starting host: **one A100 80GB**, 8–16 allocated vCPUs, 64GB RAM
(128GB preferred), and **200GB SSD**. The default GPU-memory check requires
70GiB available device capacity, so the default package targets an 80GB card.
These are planning allocations, not measured minimum requirements. A cheaper
48GB GPU needs a separate smoke assessment before lowering that check.

Use a verified, reliable on-demand offer and an x86_64 Linux container with SSH.
An existing PyTorch 2.0.1/CUDA 11.8 runtime image is a suitable base; the package
creates its own environment rather than depending on the template's packages.
Required host commands: `bash`, `python3` (3.9+), `git`, `curl`, `sha256sum`.
`unzip` is useful for unpacking this package. On a minimal Ubuntu container,
install missing OS utilities before launching it. No CUDA compiler is needed:
Uni-Core extensions are fixed OFF for all arms.

All mutable paths and the physical GPU index are in `config.local.json`, copied
from the example. `work_root` must live on storage you will preserve across
sessions. Relative paths under `paths` must remain inside that root. GPU 0 is
the default; exactly one GPU must become visible through CUDA_VISIBLE_DEVICES.
Keep 48×4 accumulation, seed 42, 200 epochs and patience 2000 unchanged.
The prepared commands use study seed 42 for scoring as well as training;
upstream test.sh's example uses 1. This choice is declared before any scoring,
recorded in the actual command file, and kept fixed across all arms.

The resolved Linux lock contains 270 packages (~3.17GB compressed). Selected
Drive releases total roughly 8.7GB compressed, plus ~381MB of initialization
weights. Extraction, environments and retained optimizer checkpoints require
additional space. The driver checks for 100GB free before setup; 200GB allocated
provides headroom. Confirm the offer's storage charges before renting.

Network endpoints: github.com, api.github.com, raw.githubusercontent.com,
codeload.github.com, conda.anaconda.org, huggingface.co and its download/CDN
hosts, drive.google.com, drive.usercontent.google.com, googleusercontent.com,
pypi.org and files.pythonhosted.org.
The private study repository is **not** needed for A: its instructions,
validator, applier, manifest and two specs are included at the exact commit in
`study/SOURCE.json`. Public release downloads need no personal credentials.

## Upload and launch

Upload `bindclip-vast-runpack.zip` and its `.sha256` file to the rented host.
From that directory:

```bash
sha256sum --check bindclip-vast-runpack.zip.sha256
unzip bindclip-vast-runpack.zip
cd bindclip-runpack
cp config.example.json config.local.json
```

Edit `work_root` and `gpu_index` in `config.local.json` if needed. The one command
that starts the complete A sequence is:

```bash
bash launch.sh config.local.json checkpoint-a
```

Run it inside `tmux` or another persistent SSH session. `launch.sh` verifies the
bootstrap binary's published SHA256, builds the locked environment, then starts
the driver with that environment's Python. The driver verifies the package
manifest before doing work. Config-local changes are intentionally excluded
from the bundle manifest; changing experiment configuration after a completed
step causes its provenance signature to fail.

To inspect the plan without installing anything:

```bash
python3 run.py plan
```

For step-by-step execution, use `setup`, `gpu-check`, `download`, `prepare-data`,
`a1`, `profile`, `a2`, `smoke`, then `validate` in that order:

```bash
bash launch.sh config.local.json setup
bash launch.sh config.local.json gpu-check
```

## What happens and where it stops

The first GPU check imports the model, checks exact torch/CUDA/RDKit pins,
performs a small PyG CUDA operation, and asserts exactly one GPU and the memory
threshold. This happens before the large data downloads.

Downloads are explicit file IDs for UniMol-negative training and validation,
the BindCLIP hard-negative checkpoint, DUD-E, processed LIT-PCBA, and the
predecessor archive **only for dictionaries**. No predecessor LMDB or checkpoint
is substituted. Official DP Technology Uni-Mol initialization weights are
downloaded from a pinned author-model revision with published SHA256 values.
Drive lacks published file SHA256 values here: the package checks released
sizes, tests archives, records first-download hashes, and verifies the actual
training content against the supplied spec before scoring/training.

Archive layouts are checked, including 102 DUD-E targets, 15 LIT-PCBA targets,
and exactly one released hard-negative checkpoint. An unexpected archive layout
stops for inspection; it does not guess which file to score. Training filenames
are linked to those the released loader actually expects. Source fields and
digest must pass `apply_variant.py --check-source`.

A1 records the **actual installed** pip freeze, import output, hardware,
source check and summary. The cross-platform solve is not represented as a
completed A1. The prepared evaluation checksum listing is copied into the
submission once and checked, never regenerated. Later stages abort if pip
freeze or the frozen evaluation code differs.

Profile scores one target per benchmark, using an isolated directory view of
the same released files. It projects full A2 cost from the measured rates and
stops before full scoring if the estimate exceeds five GPU-hours. This estimate
includes scaled process-startup overhead and can be conservative. Every A2
inference subprocess also has the remaining five-hour allocation as its timeout.

Full A2 preserves the upstream target/molecule order, labels, ranking and
metrics. The CLI batch argument is recorded, but the target encoders in this
upstream revision hardcode batch size **64**; changing `--batch-size` alone
does not reduce their memory use. This is one reason for starting with 80GB.
No such execution patch is included.

The per-target dump stores all existing metric columns plus exact score/label
arrays. Target sets, counts, finite metrics, upstream printed macro means,
and agreement with the profiled targets are checked. Offline BEDROC80.5 must
reproduce the upstream values; BEDROC85 is written separately. **One gate**:
DUD-E AUROC against 0.8014, within 10% relative. A failed gate stops before smoke.
No failure automatically creates an issue or comment.

Smoke uses the first 512 distinct `(smi,pocket)` groups in LMDB cursor order,
preserving all raw records in those groups. It keeps the full released
validation set, trains one epoch with batch 48/update 4, writes a checkpoint,
and strictly reloads the model state on GPU. It records exact subset keys and
hashes and extrapolates each arm to 200 epochs from nominal optimizer updates.
Startup, full validation and checkpoint I/O are included, so the estimate is
explicitly qualified and must be reviewed. If the smoke epoch was interrupted,
the package records the checkpoint evidence but refuses to fabricate a complete
epoch timing; a fresh timing run is required in a separate work_root.

The final step assembles the report and runs the unmodified study validator.
It stops for checkpoint-A PR review. B requires A merged; C requires B merged.

Every other stop point is an explicit error: unsupported OS/architecture,
insufficient disk, missing tool, unavailable download/quota, bad size/hash or
archive path, wrong checkout/environment/source schema/digest, altered marker
inputs or outputs, stale run lock, process failure/timeout/OOM, missing target
or metric output, missing checkpoint/reload failure, and validation failure.
Full logs remain in out/. Do not edit a script while a job is active.

## Resume, inspect and collect

Repeat the same command/config after resolving an external interruption.
Completed steps are skipped only when their input and output hashes match.
Partial downloads use resume support. Failed inference benchmarks are rerun as
whole benchmarks; completed benchmarks are retained. Failed training uses the
same persistent save directory and Uni-Core's checkpoint_last.pt restore;
optimizer, scheduler and dataloader reset flags are never supplied.

An unclean shutdown can leave `out/RUNNING.lock`. Confirm the recorded process
is no longer running before removing only that stale lock. The lock prevents
two drivers from changing the same work_root at once. If moving hosts, restore
the full work_root to the same absolute path; setup rebuilds the pinned
environment and compares it with the saved A1 baseline.

`out/timings.json` records successful and failed steps, wall time, GPU index
and nvidia-smi before/after. Logs stream to disk while each subprocess runs;
use `tail -f` on the relevant `log.txt`. The output submission lives at
`out/submissions/05-bindclip/`, with A1/A2/A3 summaries, logs, per-benchmark CSVs,
score arrays and alpha comparisons. A2 also has a combined per_target.csv for
convenience; each summary result points to its own benchmark's CSV.

Back up **out/** and **checkpoints/** after each session. Also preserve inputs,
downloads and sources to avoid downloading them again. Vast local volumes are
host-bound; keep an external copy before changing hosts or destroying a rental.
No storage cleanup or instance shutdown is automated.

After the real A run passes, copy its submission contents back into this study
repository. Replace the preparation-only code/run.sh with the generated actual
command record. The generated report contains preparation context followed by
actual cloud evidence; review cost qualification and any contention before PR.

## Later stages, only after review

The explicit commands below verify merged PRs using read-only GitHub GETs.
Set `GH_TOKEN` in the shell if the study repository is private; never put it
in config, a notebook, or this package. Use the merged prerequisite PR number
in place of the illustrative shell variable. The package checks its repository,
branch, merge state and the exact prerequisite summary at the merge commit.

```bash
bash launch.sh config.local.json b --merged-pr "$CHECKPOINT_A_PR"
bash launch.sh config.local.json c --variant bindclip_unimol_ligandish --merged-pr "$CHECKPOINT_B_PR"
bash launch.sh config.local.json c --variant bindclip_unimol_ligandish_matched --merged-pr "$CHECKPOINT_B_PR"
bash launch.sh config.local.json validate
```

C uses the bundled variant specs and unmodified applier, checks full source
and output content digests, and changes only the training input. B/C preserve
the same configuration, seed, environment, code and best-checkpoint rule.
Resume counts and B-versus-released AUROC differences are added to the report.

## Test status

See `TEST_STATUS.md`. Linux installation, full downloads, real-data source
verification, model/CUDA import, profiling, scoring, smoke training and full
retraining **have not executed yet**. No GPU capacity or runtime is guaranteed
by the dependency solve or fixture tests. The first rental run supplies that
evidence; a pre-rental package cannot honestly supply it.

## Repair for the first pre-A1 MKL import failure

The first cloud setup exposed PyTorch's `iJIT_NotifyEvent` incompatibility with
MKL 2024.1+. The corrected lock pins MKL 2024.0.0 and its matching BLAS packages;
torch remains 2.0.1 and CUDA remains 11.8. See
https://github.com/pytorch/pytorch/issues/123097 .

Upload `bindclip-vast-runpack-mklfix.zip` into /workspace, then run:

```bash
cd /workspace
unzip -o bindclip-vast-runpack-mklfix.zip
cd bindclip-runpack
python3 repair_mkl_setup.py config.local.json
bash launch.sh config.local.json setup && bash launch.sh config.local.json gpu-check
```

The repair helper requires that A1 has not completed. It changes only the
environment prefix to `env-mkl2024` and preserves the failed prefix, download
cache, source checkouts and logs. No instance replacement is needed. The new
setup checks torch import before installing Uni-Core and verifies native conda
packages as well as pip freeze. The corrected Linux import still needs the
cloud retry to verify it.

## Repair for the subsequent pip-check failure

The MKL repair passed torch import and Uni-Core installation. Pip-check then
found torchtriton's missing `cmake` and `lit` distributions and BioPandas's
exact `looseversion==1.1.2` requirement. The current package pins that conda
dependency and installs SHA256-locked cmake 3.27.9 and lit 16.0.6 without
resolving additional dependencies. Lit is a small pure-Python source build;
the cmake Linux wheel is prebuilt. All model/CUDA pins and evaluation hashes
remain unchanged. For the already-created pre-A1 instance:

```bash
cd /workspace
unzip -o bindclip-vast-runpack-depsfix.zip
cd bindclip-runpack
python3 repair_mkl_setup.py config.local.json --prefix env-depsfix
bash launch.sh config.local.json setup && bash launch.sh config.local.json gpu-check
```

This uses the existing instance and package cache, keeps all failed-prefix logs,
and refuses to switch prefixes if an A1 baseline already exists. The fresh
prefix avoids disguising pip overrides as the old conda lock.
