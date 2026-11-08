# BindCLIP — 05-bindclip

This section records the prepared protocol; the executed-cloud-evidence section
below supplies actual results. Preparation alone does not complete any checkpoint.
Execution uses a rented Vast.ai Linux GPU; the laptop controls and collects runs.

## Protocol and provenance

BindCLIP is pinned to `356ea5cedd41e04c28703a1a6ca30b3733d3af1d` and Uni-Core to
`ace6fae1c8479a9751f2bb1e1d6e4047427bc134`. Uni-Core CUDA extensions are OFF
throughout A2, B and C. The exact environment is exported at A1; subsequent
stages abort on a different pip freeze. The prepared explicit conda lock is a
cross-platform solve, not evidence of an installed environment.

The selected training version is UniMol hard negatives, corresponding to the
main-model ablation in the author preprint. B uses released training data;
C uses only `bindclip_unimol_ligandish` and `bindclip_unimol_ligandish_matched`.
The predecessor training archive supplies dictionaries only; its LMDB is never
used for BindCLIP training or validation.

The recipe is batch 48, accumulation 4 (effective 192), seed 42, 200 epochs,
patience 2000, and the best validation-BEDROC checkpoint. The study's fixed seed
42 is also used for inference; upstream test.sh shows 1. This CLI choice is
fixed before scoring and recorded in code/run.sh. The maintainer resolved
the preprint's 100-epoch discrepancy in favor of the released 200-epoch script.
No run is shortened without prior review of the smoke-based estimate.

## References and scope

Source: [arXiv:2602.15236v1, 2026-02-16](https://arxiv.org/html/2602.15236v1).
ACM DOI 10.1145/3770855.3819040 could not be accessed through the web reader.
The DUD-E gate uses Table 2 AUROC 80.14% (0.8014); Table 1 LIT-PCBA AUROC is
59.15% (0.5915), reported without a second gate. Tables aggregate five seeds.

The code's BEDROC alpha is 80.5 although the preprint says 85. Keep official
metrics unchanged; use the saved score arrays for the separately labelled
offline alpha comparison. FEP+ is out of scope by maintainer decision: no FEP
or Kendall evaluator, processed-input mapping or usable numeric table was found
in the pinned release; test.py dispatches only DUDE and PCBA.

## Changes to upstream

`changes.diff` has three hunks in unimol/tasks/drugclip.py: add one file-writing
helper; call it after existing LIT-PCBA metrics; call it after existing DUD-E
metrics. It writes existing per-target values and score/label arrays. No metric,
target order, label, molecule set or checkpoint loader changes. Checksums cover
all 49 upstream unimol Python files and test.sh. The listing is fixed before A1
and never regenerated between stages.

## Cost and continuation

GPU-hours measure allocated GPU process wall time, including imports and failed
attempts. Download/install time is recorded separately. Timings include
nvidia-smi before and after each step to expose contention. Per-arm estimates
use the measured smoke epoch and nominal optimizer-update counts, including
startup, full validation and checkpoint overhead; inspect these limitations
before approving B or C. Fixed 200 epochs is the stop condition.

Checkpoint directories and optimizer state persist under work_root. No reset
flags are supplied; Uni-Core resumes checkpoint_last.pt automatically. Session
resume counts are recorded for each full training arm. Back up the entire out/
and checkpoint directories before changing or destroying a Vast instance.

## Problems and unexercised steps

The first cloud setup stopped before A1 on `iJIT_NotifyEvent`: the initial lock
selected MKL 2024.2.2, incompatible with legacy torch import. The lock now pins
MKL 2024.0.0 with matching BLAS packages, following PyTorch issue #123097. The
torch, CUDA, model and metric code pins are unchanged. The failed attempt's
logs and timing remain in out/; a new prefix preserves that evidence. A1 has
not completed, so no scored environment baseline is being replaced.

The MKL-fixed retry passed torch import and Uni-Core installation. Pip-check
then stopped on missing torchtriton cmake/lit distributions and BioPandas's
exact looseversion requirement. The package now pins looseversion 1.1.2 and
SHA256-locked cmake 3.27.9/lit 16.0.6 supplements. These are environment-only
repairs before A1; the evaluation patch/checksum candidate is unchanged.

[Issue #10](https://github.com/kongwoang/Intro2DS/issues/10) resolves the alpha,
epochs, Uni-Core revision and FEP+ scope. No new issues or comments are automated.
The study instructions and variant applier/specs are bundled from the exact
study commit in study/SOURCE.json. This package follows RUNPACK.md.

Before the first cloud run, Linux environment installation, imports, downloads,
source verification, scoring and training remain unexecuted. Any failure stops
with complete logs; runtime evidence below supersedes preparation status for
the stages actually completed. No synthetic metrics enter submission results.
