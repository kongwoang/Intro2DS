# Report — HypSeek (assignment: 02-hypseek)

**Status as of 24 October 2026:** A1 environment verification and source-integrity checks have passed the current submission validator. A2 has one completed DUD-E/inha GPU smoke evaluation, not a full benchmark reproduction. A3, B, and C have not been run.

---

## A1 — environment

I reconstructed the HypSeek inference environment on Kaggle using an isolated Python 3.11.8 virtual environment created with `uv`. The recorded environment uses PyTorch 2.7.0+cu118 (CUDA runtime 11.8), NumPy 1.26.4, and version-pinned Python dependencies; the resolved environment contains 75 entries in `A1_env/requirements.txt`. This approach avoided reliance on Kaggle's default Python 3.13 environment and kept the project-specific dependencies separate. Both HypSeek (`65520f347ac98a2cf2d6f80c64873763211248cc`) and Uni-Core (`ace6fae1c8479a9751f2bb1e1d6e4047427bc134`) were checked out at fixed commits. No tracked upstream source files were modified.

The Kaggle environment reported **two NVIDIA Tesla T4 GPUs, each with 15,360 MiB of VRAM**, driver 580.178.04 (which reports CUDA 13.0 capability); PyTorch itself uses the CUDA 11.8 runtime. The single-target GPU smoke test used one GPU; the second GPU was not used for that inference. Import checks of HypSeek/Uni-Core and relevant dependencies passed. The A1 evidence is recorded in `A1_env/import_test.txt`, `nvidia-smi.txt`, `requirements.txt`, and `summary.json`. GPU allocation and usage must not be confused with the mere presence of two devices.

At checkpoint A, I froze 52 evaluation/model/data-loader source files in `code/frozen.sha256`, spanning HypSeek and Uni-Core. All 52 files passed `sha256sum -c` against the two pinned local repositories. The SHA256 of the **listing file itself** is `32225f5fcc427ef46881ba516ed956ae6485fb8cdf0a63a1d506fdf9859d2f4f`, and the same value is recorded in `A1_env/summary.json` as `code.frozen_sha256_file`. Git attributes preserve LF line endings for this listing. This listing is fixed for A2/A3/B/C and must not be regenerated silently.

The local reproducibility entry point is `code/run.sh`, accompanied by external helper scripts. Its `a1` and `a2-inha` modes are a **reconstructed replay procedure** derived from the recorded Kaggle notebook cells, not a verbatim chronological transcript of Jupyter commands. Bash and Python syntax checks passed, and the current submission validator returned `✓ 02-hypseek`; a fresh, end-to-end Kaggle execution of the replay script has not yet been verified. The `a2-inha` mode is an explicit GPU operation and is not run by the default/help mode.

## A2 — reproducing the published numbers

The comparison source is Wang et al., *Learning Protein-Ligand Binding in Hyperbolic Space*, **Table 1, Section 5.2 (Virtual Screening)**, arXiv:2508.15480v2, https://arxiv.org/pdf/2508.15480. For **DUD-E (102 targets)**, the published HypSeek results are AUROC **0.9435**, BEDROC80.5 **0.7892**, and EF@1% **51.44**. For **LIT-PCBA (15 targets)**, the corresponding values are **0.6210**, **0.1196**, and **6.81**. These are benchmark-level values, not target-specific scores. The assignment's DUD-E EF@1% relative-gap requirement cannot yet be evaluated because the complete 102-target result has not been produced.

I used the author-shared screening checkpoint `checkpoint_avg_41-50_vs.pt` (SHA256 `d66859cd964e370df01d77697d517b7a5e52dbf821236a25622f326417c419d4`; 1,555,412,457 bytes), not the affinity-ranking checkpoint. Strict model loading succeeded with 619 state-dictionary keys and no missing or unexpected keys. The protein encoder is based on the `facebook/esm2_t12_35M_UR50D` model with cached snapshot revision `6fbf070e65b0b7291e7bbcd451118c216cff79d8`.

A **single-target GPU smoke run for DUD-E/inha** completed. Its results were 2,343 ligands, including 43 positives, AUROC **0.79949444**, BEDROC80.5 **0.58705643**, and EF@1% **36.32558140**. Additional measured enrichment factors were EF@0.5% **54.48837209**, EF@2% **20.86788718**, and EF@5% **11.54414663**. The independent scikit-learn AUROC check agreed with the original metric computation. The recorded inference interval was approximately **137.08 seconds**; the measured PyTorch peak allocated GPU memory was approximately **361.9 MiB**, excluding framework/driver overhead and other allocations. This is **not** a measured full-run wall-clock or GPU-hour budget.

The `inha` result must **not** be compared directly with the published DUD-E mean EF@1% of 51.44 to claim a reproduction gap: the reference covers 102 targets, whereas the smoke run covers one. A dataset inventory verified 102 DUD-E target directories and 101 distinct UniProt accessions mapping to those targets. The previous runtime reset removed unsaved GPU output artifacts and the 102-target FASTA staging backup; the numerical smoke findings remain in the execution record, but the full raw evidence package must be regenerated and saved persistently if required for submission. A full per-target CSV, aggregate DUD-E summary, DEKOIS evaluation, and LIT-PCBA evaluation are still pending. No aggregate relative gap or A2 gate verdict is claimed.

## A3 — smoke train, and what the real runs will cost

**Not started.** I have not yet trained one epoch on a defined subset or measured an epoch duration. Consequently, there is no defensible extrapolated wall-clock or GPU-hour cost for checkpoint B or any C variant. The 137.08-second `inha` inference measurement is not suitable as a training-cost estimate. Before requesting expensive training runs, A3 must record the subset size, model/checkpoint initialization, training command, GPU type/count, batch size, gradient-accumulation settings, measured epoch wall time, and the extrapolation method for the full 50-epoch schedule and each variant. The course budget/approval decision will then be based on measured training work rather than a guess.

## B — retrain on the released training data

**Not started.** There is no new retrained checkpoint, benchmark score, wall-clock measurement, or GPU-hour total. Once approved, training must use the released training data with fixed settings and report the prescribed average of epochs 41–50. Results will be compared against the author-released VS checkpoint scored in A2; agreement is not assumed. The released training-data source and integrity checks must also be documented before training begins.

## C — retrain on the supplied variants

**Not started.** No variant-specific training run, averaged checkpoint, metric, or compute cost is available. A separate subsection for each actual supplied variant ID will be added after the course-provided variant manifests are verified and runs are approved. The same frozen benchmark evaluation path and checkpoint-selection rule will be used unless the assignment explicitly authorizes a change.

## Changes to upstream code

**None.** `code/changes.diff` is empty and its SHA256 is `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`. The local `code/a235_*.py` and `code/a238_*.py` scripts provide external preflight, staging, integrity checks, reporting, and replay orchestration. They are submission-side utilities; they do not modify the frozen HypSeek or Uni-Core repositories. Any future upstream modification would need its own justified diff and an explicit integrity review rather than silently changing the frozen source.

## Problems

The released author checkpoint was obtained separately from the main upstream source repository and has to be tracked by its SHA256; it must not be confused with a locally retrained checkpoint. Kaggle sessions can reset, so unsaved evidence, FASTA files, and in-memory environment state are not durable; every future scoring/training run must export its logs, per-target outputs, checkpoint hashes, and measured resource usage to persistent storage. The local replay script currently passes syntax and repository validation but has **not** been demonstrated end-to-end on a clean Kaggle GPU runtime. The validator's `run.sh` placeholder detection flags any file containing both angle-bracket characters, including valid shell redirection/heredoc syntax; using separate Python helpers avoided that false positive without changing the upstream evaluator.

Only DUD-E target inventory and one `inha` inference have been verified; DEKOIS and LIT-PCBA benchmark data and full reproduction results require further checks. The published benchmark-level mean must not be treated as the expected score of an individual target. For the affinity-ranking/FEP pathway, the public package used here does not provide the required benchmark result and edge CSV artifacts, so that task is not reported as reproduced. The A1 `wall_clock_hours = 0.0` and `gpu_hours = 0.0` fields reflect the environment-verification-only reporting convention, **not** a measured claim that setup consumed no elapsed time. Subsequent training and evaluation summaries will record actual measured wall-clock and GPU-hour values.

### A2.37 DUD-E pilot and GPU cost (2026-10-25)

**Status:** PARTIAL REPRODUCTION — 5/102 DUD-E targets completed.

Evaluation uses the official HypSeek VS checkpoint averaged over
epochs 41–50. No model training or weight updates were performed.

| Target | Ligands | AUROC | BEDROC80.5 | EF@1% |
|---|---:|---:|---:|---:|
| inha | 2343 | 0.799494 | 0.587056 | 36.325581 |
| ampc | 2898 | 0.827778 | 0.214090 | 12.491379 |
| sahh | 3512 | 0.995241 | 0.851876 | 48.003527 |
| fabp4 | 2796 | 0.953515 | 0.667299 | 40.367781 |
| pur2 | 2750 | 0.998333 | 0.944610 | 53.035714 |

All five GPU runs passed. Evidence ZIPs were downloaded to
the local 25-10 backup folder, with matching SHA256 hashes
and successful ZIP integrity checks.

**Cost inventory:**
- DUD-E targets inventoried: 102/102.
- Completed: 5; remaining: 97.
- Ligands remaining: 1,419,237.
- Five-pilot measured wall-clock total: 751.06 seconds.
- Remaining time scenarios:
  - Constant per-target runtime: 4.05 hours.
  - Assumed 60-second overhead plus ligand-dependent cost: 12.27 hours.
  - Same model with 50% buffer: 18.41 hours.
  - Runtime proportional to ligand count: 20.71 hours.

These are preliminary scenarios, not validated runtime predictions.
The five completed targets are relatively small, and Kaggle
GPU-hour accounting has not yet been established.

**Decision:** Pause full DUD-E evaluation pending confirmation of
resource budget and reproduction scope. DEKOIS, LIT-PCBA and A3
are not included in the estimates.

The five-target metrics are not the full 102-target DUD-E macro-average.

**Cost evidence:** a237_dude_cost_estimation_20261025.zip
was backed up locally and passed ZIP integrity verification.
