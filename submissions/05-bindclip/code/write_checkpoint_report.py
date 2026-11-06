"""Write the final review narrative from verified cloud artifacts; preserve all numeric artifacts."""
import json
from pathlib import Path

SUB = Path(__file__).resolve().parents[1]


def main():
    audit = json.loads((SUB / "preflight/checkpoint-a-review.json").read_text())
    summaries = {stage: json.loads((SUB / stage / "summary.json").read_text())
                 for stage in ("A1_env", "A2_reproduce", "A3_smoke")}
    a1, a2, a3 = (summaries[s] for s in summaries)
    smoke = audit["smoke"]
    results = a2["results"]
    total_gpu = sum(s["run"]["gpu_hours"] for s in summaries.values())
    total_wall = sum(s["run"]["wall_clock_hours"] for s in summaries.values())
    metric_rows = "\n".join(f"| {r['benchmark']} | {r['n_targets']} | {r['metrics']['auroc']:.8f} | {r['published_reference']['value']:.4f} | {r['published_reference']['relative_gap_pct']:+.4f}% | {'yes' if r['published_reference']['gate'] else 'no'} |" for r in results)
    label_rows = "\n".join(f"| {b['benchmark']} | {b['n_total']:,} | {b['n_actives']:,} |" for b in audit["benchmarks"])
    alpha_rows = "\n".join(f"| {b['benchmark']} | {b['bedroc_alpha80_5']:.8f} | {b['bedroc_alpha85']:.8f} |" for b in audit["benchmarks"])
    cost_rows = "\n".join(f"| {name} | {item['n_records']:,} | {item['hours']:.2f} |" for name, item in audit["estimated_training_gpu_hours"].items())
    costs = "\n".join(f"| {stage} | {s['run']['wall_clock_hours']:.6f} | {s['run']['gpu_hours']:.6f} |" for stage, s in summaries.items())
    text = f'''# Report — BindCLIP — 05-bindclip

Checkpoint A is complete: environment/source checks, released-checkpoint scoring,
one-epoch smoke training, checkpoint reload and submission validation passed.
B and C have not started and remain subject to the merged-review gates.

## A1 — environment and source verification

Executed on one rented NVIDIA A100-SXM4-80GB (79.27 GiB reported), Linux x86_64,
Python 3.10.22, PyTorch 2.0.1/CUDA 11.8, PyG 2.3.1 and RDKit 2022.09.5.
Uni-Core is pinned to `ace6fae1c8479a9751f2bb1e1d6e4047427bc134` and built
without CUDA extensions, a choice preserved for A2/B/C. The host driver is
610.57.04. The laptop was used for orchestration and subsequent CPU artifact
verification; its original import failure is not the experiment environment.

BindCLIP is pinned to `356ea5cedd41e04c28703a1a6ca30b3733d3af1d`.
`code/run.sh` is the cloud command record; `runpack/launch.sh` is the reusable
entry point. `code/changes.diff` adds target output only. The exact cloud
`code/frozen.sha256` listing was copied here unchanged, not regenerated; its
SHA256 is `{audit['frozen_listing_sha256']}`.

`A1_env/requirements.txt` is the observed `pip freeze --all` snapshot. Conda
packages retain build-machine file URLs in that snapshot, so it is not a
standalone pip installer. Rebuild using `A1_env/conda-linux-64.lock`,
`A1_env/pip-tools.lock`, and the pinned Uni-Core source, then compare the
installed freeze. Native conda versions/builds are also checked. The first
setup exposed legacy torch versus MKL 2024.2.2 incompatibility; MKL is pinned
to 2024.0.0 with matching BLAS. Subsequent pip-check findings were resolved
with looseversion 1.1.2 and SHA256-locked cmake 3.27.9/lit 16.0.6. These are
environment repairs, not edits to model or metric arithmetic.

The released **UniMol hard-negative** archive is used. Source verification
passed at 66,164 records with content digest
`{a1['environment']['source_digest_ok']}`. The applier also checked the
archive-specific record field names. The predecessor archive supplies only
dictionaries; its train/valid LMDBs and released checkpoint are never substituted.
Actual command output is in `A1_env/source-check.log`.

## A2 — reproducing the published numbers

The hard-negative checkpoint was selected before scoring, following the main
configuration in the author preprint's Tables 1 and 3; no benchmark-based
checkpoint selection was performed. Scored checkpoint SHA256:
`{a2['run']['checkpoint_sha256']}`.

Reference: [arXiv:2602.15236v1, 2026-02-16](https://arxiv.org/html/2602.15236v1),
Table 2 for DUD-E and Table 1 for LIT-PCBA. The ACM DOI
10.1145/3770855.3819040 returned 403 through the available reader, so the source
is explicitly the preprint. Its tables aggregate five training seeds; this
experiment scores one released hard-negative checkpoint. AUROC is the first
metric in both tables. The study seed is 42 for scoring and training; upstream
test.sh's example seed is 1. This CLI choice was declared before scoring and
appears in the command record. The training checkpoint rule is best validation
BEDROC, taken from bindclip.sh and preprint Appendix A.7.

| Benchmark | Targets | AUROC | Reference | Relative gap | Gated |
|---|---:|---:|---:|---:|---|
{metric_rows}

Exactly one gate is set, DUD-E AUROC, and its 10% relative threshold passes.
Each benchmark summary points to its own complete per-target CSV, with all
six metric columns computed by upstream. The combined CSV is supplemental.
The evaluator's internal target-encoding batch is 64, despite its CLI batch
argument of 8; num_workers is 0. No batching implementation was patched.

Both benchmarks use the released processed LMDBs. Labels come directly from
their `label` fields through upstream's loader, not from reinterpreting SMILES
membership. No deduplication or relabeling was performed. Counts from the
actual saved evaluator arrays are:

| Benchmark | Molecules | Actives |
|---|---:|---:|
{label_rows}

Thus LIT-PCBA is the 2,807,612-molecule processed form, not the 2,808,770-line
raw form. DUD-E's actual 22,800 active labels differ from the preprint's 22,886
description; the records were not changed to force agreement. Individual target
counts, including LIT-PCBA overlaps as already encoded in the release, are
reported exactly as evaluated.

The official BEDROC alpha stays **80.5**. Offline recomputation at both alphas
uses the same saved scores and ranking operation, and is kept separate:

| Benchmark | BEDROC 80.5 | BEDROC 85 |
|---|---:|---:|
{alpha_rows}

Using 85 does not recover the paper's BEDROC values. Per-target alpha comparisons
and raw arrays are included. FEP+ was removed from scope in issue #10: the
pinned release exposes DUDE/PCBA only and contains no FEP/Kendall evaluator or
released processed-input mapping. It has no empty `results` entry.

### Profile/full consistency review

The wrapper initially rejected tiny AUROC/BEDROC differences because its
post-processing check required 1e-10 agreement. Both full inference runs had
already finished. No official metric was rounded, replaced or recomputed with
a different definition, and no GPU inference was repeated to select a result.
Separate CPU post-processing recovery verified all target dumps, upstream
printed macro means, original input/checkpoint/environment/code fingerprints,
and offline BEDROC80.5 consistency before registering completed outputs.

For DUD-E/aa2ar, all 32,010 molecules have one conformer and the pocket has 216
non-hydrogen atoms. For LIT-PCBA/ADRB2, all 312,418 molecules have one conformer
and eight pockets have 249–418 non-hydrogen atoms. Thus the unstable None-epoch
seed cannot change sampled geometry for either profiled target. Labels, all
four EFs and top-1% membership match exactly. Maximum score differences were
0.00048828125 and 0.000732421875, below the fixed unit-scale FP16 epsilon
0.0009765625. AUROC differences were 0.0000123713 and 0.0000171348; BEDROC
differed by 0.0000574154 and zero. These are FP16-level differences with an
undetermined internal numerical cause. The recovery criterion is a documented
replacement for the wrapper's post-processing check, not a change to the
paper-reproduction gate. Both receipts, notes and helper source are retained.

The upstream `numpy_seed` hashes `(seed, epoch, index)` while inference can
leave epoch=None. Independent cloud processes showed different derived seeds
despite fixed PYTHONHASHSEED. This is a separate reproducibility concern for
targets requiring conformer sampling or cropping. It was not patched, nor was
its impact across every benchmark target established. No new issue/comment
has been posted without the user's authorization.

## A3 — smoke train, reload and cost estimate

One epoch trained on {smoke['groups']} distinct `(smi,pocket)` groups, preserving
all {smoke['records']:,} raw records in those groups; selection was the first
groups in released LMDB cursor order, not a uniform random sample. Original
keys and subset/source hashes are in `A3_smoke/cost_estimate.json`. Validation
uses the complete released validation set (263 examples). Batch 48, accumulation
4, seed 42 and the original training recipe were retained except the smoke
epoch cap of one.

The process took {smoke['total_process_seconds']:.6f} seconds, with
{smoke['reported_training_wall_seconds']:.2f} seconds reported by the training
meter. There were {smoke['nominal_updates']} nominal accumulated batches and
{smoke['successful_updates']} successful optimizer updates: two initial FP16
gradient overflows reduced the loss scale from 4 to 2 to 1, after which training
continued. The log records epoch 1 and 9 updates. The checkpoint was written,
then reloaded strictly into the complete {smoke['reload']['parameters']:,}-parameter
model on GPU. The reload log's iterator counter is 2; this is not a second
trained epoch. Smoke checkpoint SHA256:
`{a3['run']['checkpoint_sha256']}`.

The released script sets 200 epochs and patience 2000; patience does not stop
the 200-epoch run. Issue #10 resolves the preprint's 100-epoch discrepancy in
favor of that script. Checkpoint selection maximizes validation BEDROC.

The generated conservative estimate scales the whole measured smoke process
(startup + training + validation + checkpoint I/O) by nominal accumulated-batch
counts, then by 200 epochs. The denominator is 11 attempted batches, not 11
successful optimizer updates. Released data requires 345 nominal batches per
epoch and each variant 307:

| Arm | Records | Estimated GPU-hours, 200 epochs |
|---|---:|---:|
{cost_rows}

Total B plus both C arms: **{audit['estimated_total_b_plus_c_gpu_hours']:.2f} GPU-hours**
(about {audit['estimated_total_b_plus_c_gpu_hours']/24:.2f} days on one GPU).
This is a budget estimate, not a measured full-epoch runtime. Scaling fixed
startup/validation/I/O overhead overstates part of the cost; limited update
count, warmup/overflow behavior and non-random atom-size composition also limit
precision. A larger timing sample would improve confidence before committing
to the full budget. No expensive arm has been started or approved by this report.

## Recorded cost

| Stage | Wall-clock hours | GPU-hours |
|---|---:|---:|
{costs}
| Total | {total_wall:.6f} | {total_gpu:.6f} |

These figures sum recorded step wall times, not all elapsed rental time.
Environment/download steps are recorded as non-GPU work. Inference, import,
smoke and reload intervals are GPU process wall time, including the two
post-processing-failed scoring attempts whose results were later recovered.
Per-step nvidia-smi records are retained in the evidence archive's timings.json.

## Changes to upstream code

The three `changes.diff` hunks are justified as follows: add a file-writing
helper for existing metrics and score/label arrays; call it after existing
LIT-PCBA metric calculation; call it after existing DUD-E metric calculation.
No metric, target/molecule order, label, dataset membership or checkpoint
loader was edited. The diff SHA256 is `{audit['diff_sha256']}`.
AST comparison confirms removing those additions restores the original task
module. Environment pins, the orchestrator and separate offline/recovery
helpers are supplied alongside this diff. The immutable cloud runpack is
retained unchanged after its successful setup.

## Independent artifact review and remaining work

The uploaded archive SHA256 and all 323 export-manifest plus 35 bundle-manifest
entries verified. Independent CPU review used the recorded NumPy 1.24.4 and
RDKit 2022.09.5 to recompute all six metrics on all 117 saved targets. AUROC
and EF differences were zero; maximum BEDROC difference was 1.12e-16. Counts,
macro means and both alpha comparisons matched. All stage summaries agree on
the frozen listing, diff hash and seed. Both the uploaded and local submission
validator pass. Review details are in `preflight/checkpoint-a-review.json`.

Large checkpoint binaries and LMDBs remain on the cloud volume and are excluded
from this evidence archive. Their logged fingerprints and reload evidence
were checked for consistency; their file hashes were not independently
recomputed locally. Preserve those volume copies. B requires merged checkpoint
A; each C arm requires merged B, identical code/configuration/seed/selection
rule, applier-verified source/output digests and recorded resumed-session counts.
The chosen pair is `bindclip_unimol_ligandish` and
`bindclip_unimol_ligandish_matched`; random-negative variants stay unused.
'''
    (SUB / "REPORT.md").write_text(text, encoding="utf-8")
    print("Wrote final reviewed REPORT.md from verified artifacts.")


if __name__ == "__main__":
    main()
