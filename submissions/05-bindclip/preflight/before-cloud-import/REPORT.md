# Report — BindCLIP — 05-bindclip

Status: A1, A2, A3 and the study validator completed on the rented host;
artifact collection and cost-estimate review remain pending.
The replies to [issue #10](https://github.com/kongwoang/Intro2DS/issues/10)
resolve the configuration questions; checkpoint A can proceed using those decisions.
A completion is reported by the user's cloud terminal. Both benchmarks and
the smoke epoch/reload completed; no full retraining has run. Actual artifacts remain on
the cloud host; local preparation is not substituted for those artifacts.
Work is on branch `sub/05-bindclip`.

Execution plan (2026-11-06): the user will rent a Vast.ai Linux GPU instance.
This laptop is the control machine; its Python installation and GPU do not
define the experiment environment. Build and verify A1 on the rented instance,
using the prepared package in `runpack/`, which follows the current
`RUNPACK.md` on main. No further GitHub issues or comments are authorized yet.

Preparation now includes `bindclip-vast-runpack.zip`, the Linux explicit lock,
release IDs/sizes, official initialization-weight hashes, a print-only dump
patch, stage/resume orchestration, and CPU fixture checks. Start with
`runpack/README_RUN.md`; test coverage and unexecuted GPU steps are listed in
`runpack/TEST_STATUS.md`. The study snapshot is commit
`e7cdf2aee3088c61877c1318e6829f26ac356463`. A rented A100 80GB host is now in use;
setup and GPU probe passed using the depsfix package. A1 then completed and
DUD-E scoring ran; smoke/full training have not started.

## A1 — environment

The upstream checkout at `D:/LEARN/bindclip-upstream` is pinned to
`356ea5cedd41e04c28703a1a6ca30b3733d3af1d`; it is outside the submission
repository, as contract rule 2 requires. `code/changes.diff` is a prepared
print-only patch, checked against that commit but not applied locally.

The Windows host has an NVIDIA GeForce RTX 4060 Laptop GPU with 8188 MiB VRAM.
The active Python is 3.14.2 with torch 2.14.0+cpu, CUDA `None`, and
`torch.cuda.is_available() == False`. Importing `unimol` fails at the missing
`unicore` dependency. This is a host diagnostic, not a completed attempt to
build the requested environment. Conda is absent; Docker's daemon is stopped,
and the only installed WSL distribution is docker-desktop.

`preflight/diagnostics.json`, `nvidia-smi.txt`, and `import_test.txt` contain the
actual diagnostic output. The requested Python 3.10 / PyTorch 2.0 / CUDA 11.8 /
RDKit 2022.09.5 environment has not been installed. A cross-platform solve now
pins 270 Linux packages in `runpack/conda-linux-64.lock`; it is not an installed
A1 environment or an observed pip freeze. Actual A1 evidence is captured on
the rented host. Uni-Core CUDA extensions are fixed OFF in the package.
The README leaves the Uni-Core revision unspecified; issue #10 resolves it to
`ace6fae1c8479a9751f2bb1e1d6e4047427bc134`. Record whether CUDA extensions are
built and keep that choice identical across A2, B and C.

Training data and checkpoints have not been downloaded or verified. The public
checkpoint folder was reachable using curl, although the web reader could not
open it; that is not evidence that its artifacts are missing. No
`--check-source` digest is claimed. The evaluation path remains untouched;
`code/frozen.sha256` is deliberately deferred until the permitted per-target
dump is applied, before the first scoring run. Do not freeze unpatched code
and regenerate that listing later.

## A2 — reproducing the published numbers

Completed on the cloud host according to the supplied output. DUD-E AUROC is
0.7850443928246671 (-2.040879358% versus 0.8014); LIT-PCBA AUROC is
0.5775937133854484 (-2.351020560% versus 0.5915). The single DUD-E gate passes.
Both inference outputs were retained after documented post-processing recovery.
The final a2 invocation verified and skipped both completed benchmarks, wrote
its summaries, and exited successfully. Actual JSON/CSV artifacts remain on
the rented host and still need to be collected for the submission.

LIT-PCBA's profiled ADRB2 target has 312,418 one-conformer molecules and eight
pockets with 249–418 non-hydrogen atoms, all below the crop threshold. Its
profile/full labels, all four EFs, top-1% membership and BEDROC match; AUROC
differs by 0.00001713484. Maximum score difference is 0.000732421875, within
the fixed FP16 epsilon bound. The upstream None-epoch seed defect cannot
change geometry for this profiled target either. The internal numerical cause
of these small differences remains undetermined. Both recovery receipts and
notes must accompany the final cloud report; no evaluator or metric was edited.

The [author preprint](https://arxiv.org/html/2602.15236v1) is accessible;
the assigned [ACM paper](https://doi.org/10.1145/3770855.3819040) returned 403
through the web reader. Final-publication agreement remains unverified.

Preprint Tables 1 and 3 identify the UniMol hard-negative model as the main
configuration. The planned C pair is `bindclip_unimol_ligandish` and
`bindclip_unimol_ligandish_matched`; the random pair will remain unused.

Before scoring, the planned single gate is DUD-E AUROC (first metric in Table 2),
80.14 percent / 0.8014. LIT-PCBA Table 1 AUROC is 59.15 percent / 0.5915.
These are references, not reproduced results. Tables summarize five seeds.
Appendix A.7 selects checkpoints by validation BEDROC; the planned rule is `best`,
using the released hard-negative checkpoint, never benchmark-based selection.

Section 4.1 specifies BEDROC alpha 85; upstream `cal_metrics` hardcodes 80.5.
Issue #10 instructs us to keep 80.5, avoid gating on BEDROC, and save scores and
labels for an offline BEDROC recomputation at both 80.5 and 85. The offline
comparison must remain separate from the official upstream metrics. No metric
has been changed. Upstream computes
AUROC, BEDROC, and EF at 0.005, 0.01, 0.02 and 0.05. DUD-E and LIT-PCBA require
a print-only per-target patch before freezing; label counts must come from the
actual evaluator arrays, without benchmark deduplication.

The released test entry point exposes only DUDE and PCBA. No FEP+ ranking
implementation was found in the tracked Python files. The preprint section 4.2
discusses FEP+, but an authors' evaluator and processed-input mapping still need
to be located. The maintainer has explicitly removed FEP+ from the assignment;
it is out of scope and receives no results entry. No benchmark was
scored, so there is no A2 summary or per-target CSV, and no numerical gap.

## A3 — smoke train and cost estimate

The cloud terminal reports a completed smoke epoch in approximately 0.0143 h
(51.5 seconds), and strict model reload in 0.0021 h (7.6 seconds). The study
validator then completed successfully. The generated subset provenance,
training log, checkpoint hash and cost_estimate.json must be collected and
reviewed before any full training is approved. In particular, the current
extrapolation includes startup/full-validation/checkpoint overhead, which can
substantially overestimate per-epoch cost when scaled from a small subset.
The released script uses batch size 48, update frequency 4 (effective
batch 192), seed 42, a 200-epoch cap, and patience 2000. Its checkpoint metric is
`valid_bedroc`, maximized. Preprint Appendix A.7 instead specifies 100 epochs;
issue #10 resolves this in favor of the released script: use 200 epochs and
patience 2000 for B and C and base the estimate on 200. Any proposal to reduce
all arms to 100 must be based on A3 timings and approved before training.

After clarification and A2, smoke training must prove both checkpoint writing
and reloading, and measure the subset size and time. Estimate B and each chosen
C arm separately from that measurement; preserve the seed and effective batch.

## B — retrain on released data

Not started. Requires a merged checkpoint-A PR. Use persistent save storage and
record resumed-session counts; preserve `checkpoint_last.pt` and optimizer state.

## C — retrain on supplied variants

Not started. Requires a merged checkpoint-B PR. Run `tools/apply_variant.py`
against each chosen UniMol spec only after released-source verification, and
record each full output content digest. B and C must keep identical code,
configuration, seed, and checkpoint selection.

## Changes to upstream code

The prepared `code/changes.diff` has three output-only hunks: add the dump
helper, call it after LIT-PCBA metrics, and call it after DUD-E metrics. The
helper saves existing values and raw score/label arrays. A local AST comparison
confirms every existing task statement is unchanged after those additions are
removed. The package applies the diff on the rented host and checks 50 frozen
file candidates before scoring. `code/preflight.py` remains a diagnostic
collector and does not execute model evaluation.

## Problems

Latest cloud update: DUD-E recovery passed all checks. All 32,010 aa2ar
molecules have one conformer, and its pocket has 216 non-hydrogen atoms, so the
None-epoch seed cannot change conformer/crop inputs for that target. Existing
full-run values were retained and a recovery receipt created without GPU
rescoring. The scored checkpoint SHA256 is
`6a03b657d39dba9e2149769c2702aea9a5c37834ceb4309f90ee3e29d2d3b9c1`.
The subsequent run correctly skipped DUD-E. Full LIT-PCBA inference then
completed in 0.4699 h and stopped at the same profile/full comparison guard.
Its outputs remain unaccepted pending the existing recovery script's PCBA
checks. No additional inference rerun or issue posting is needed at this point.

The first Vast setup attempt failed at torch import with `iJIT_NotifyEvent`.
The initial Linux lock selected MKL 2024.2.2; PyTorch issue #123097 documents
the same incompatibility and the MKL 2024.0.0 workaround. The prepared lock is
now corrected, retaining torch 2.0.1/CUDA 11.8 and the evaluation checksum
candidate unchanged. `bindclip-vast-runpack-mklfix.zip` includes a guarded
pre-A1 repair helper to use a fresh prefix and preserve the failed environment
and logs. No scoring or training has run; the corrected import remains pending.

The MKL repair then passed torch import and Uni-Core installation. The next
stop was pip-check: torchtriton required cmake/lit and BioPandas required
looseversion 1.1.2. `bindclip-vast-runpack-depsfix.zip` pins the exact native
dependency and SHA256-locked pip supplements, preserving the model/CUDA pins
and frozen evaluation candidate. The next cloud retry passed setup (0.0092 h)
and setup-gpu-check (0.0021 h), as shown in the user's terminal output, using
`env-depsfix` and the verified 35-file bundle. Corrected imports, pip-check and
the model/PyG GPU probe have passed. Keep the successful bundle unchanged.
A1 remains incomplete until released-data download, source verification and
evidence export. The next stages are download, prepare-data and a1.

Subsequent cloud output confirms that all eight downloads, prepare-data/source
verification and A1 export completed. Profiling passed for DUD-E (0.0082 h)
and LIT-PCBA (0.0542 h). Full DUD-E inference then ran for 0.2517 h, but the
driver rejected the post-run profile/full-target metric comparison. A2 is not
accepted and A3 has not started. Preserve the saved target CSVs and score arrays.
Static inspection found a possible upstream source of cross-process variation:
AffinityMolDataset and cropping leave epoch=None during inference, while
data_utils.numpy_seed hashes (seed, epoch, index). Hash(None) can differ across
processes even with PYTHONHASHSEED fixed. A standalone CPU-only diagnostic
script was prepared to compare saved outputs and test this mechanism on the
cloud host. No evaluation code or threshold was changed and no issue was posted.

The supplied diagnostics show 102 full DUD-E rows with macro AUROC
0.7850443928246671 versus 0.8014 reference (-2.040879358% relative). The aa2ar
profile/full labels and counts match (482/32,010); all four EFs and the top-1%
membership match. AUROC differs by 0.0000123713, BEDROC by 0.0000574154,
and maximum score difference is 0.00048828125. The sampled pocket has 216
non-hydrogen atoms and the first ten molecules each show one conformer.
The None-epoch hash is demonstrably unstable across cloud processes, but those
examples do not establish it as the cause here. The complete target's geometry
must be checked before attributing the difference to floating-point behavior.
A standalone recovery script outside the immutable bundle was prepared and
passed five synthetic CPU tests. It requires invariant target geometry, exact
EF/label/top-1% agreement, a fixed FP16 unit-scale score bound, unchanged input
provenance, all-target macro consistency and offline BEDROC80.5 consistency.
If these checks pass, it records a post-processing recovery receipt and retains
the full-run metrics unchanged, without rerunning GPU inference or changing the
predeclared paper-reproduction gate. No recovery result is yet claimed locally.

Issue #10 resolves the alpha disagreement, epoch budget, FEP+ scope, and Uni-Core
revision. Its latest reply requires reading `RUNPACK.md` before building A1;
that document and the updated assignment were read on 2026-11-06 through the
GitHub API. The earlier stop is lifted by those instructions. The suggested
shared machine is unavailable until November 15;
the user's chosen route is a rented Vast.ai instance instead.
GPU inference has now run; no training has run. A2 review/LIT-PCBA and A3 remain
outstanding. No PR requesting checkpoint-A completion is warranted.

The submission validator is expected to reject this incomplete submission:
there are no completed stages and no frozen evaluation listing. Its actual
output is saved in `preflight/validation.txt`. Those failures must be resolved
through real runs, not placeholder summaries or invented CSV rows.
