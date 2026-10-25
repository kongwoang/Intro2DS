# Report — HypSeek (assignment: 02-hypseek)

**Status as of 25 October 2026:** A1 environment verification and source-integrity checks have passed the current submission validator. A2 is a **partial reproduction: 6/102 unique DUD-E targets completed** through A2.37/A2.38 (inha, ampc, sahh, fabp4, pur2, urok). The full published-reference DUD-E gate has not been evaluated. A3, B, and C have not been run.

---

## A1 — environment

I reconstructed the HypSeek inference environment on Kaggle using an isolated Python 3.11.8 virtual environment created with `uv`. The recorded environment uses PyTorch 2.7.0+cu118 (CUDA runtime 11.8), NumPy 1.26.4, and version-pinned Python dependencies; the resolved environment contains 75 entries in `A1_env/requirements.txt`. This approach avoided reliance on Kaggle's default Python 3.13 environment and kept the project-specific dependencies separate. Both HypSeek (`65520f347ac98a2cf2d6f80c64873763211248cc`) and Uni-Core (`ace6fae1c8479a9751f2bb1e1d6e4047427bc134`) were checked out at fixed commits. No tracked upstream source files were modified.

The Kaggle environment reported **two NVIDIA Tesla T4 GPUs, each with 15,360 MiB of VRAM**, driver 580.178.04 (which reports CUDA 13.0 capability); PyTorch itself uses the CUDA 11.8 runtime. The single-target GPU smoke test used one GPU; the second GPU was not used for that inference. Import checks of HypSeek/Uni-Core and relevant dependencies passed. The A1 evidence is recorded in `A1_env/import_test.txt`, `nvidia-smi.txt`, `requirements.txt`, and `summary.json`. GPU allocation and usage must not be confused with the mere presence of two devices.

At checkpoint A, I froze 52 evaluation/model/data-loader source files in `code/frozen.sha256`, spanning HypSeek and Uni-Core. All 52 files passed `sha256sum -c` against the two pinned local repositories. The SHA256 of the **listing file itself** is `32225f5fcc427ef46881ba516ed956ae6485fb8cdf0a63a1d506fdf9859d2f4f`, and the same value is recorded in `A1_env/summary.json` as `code.frozen_sha256_file`. Git attributes preserve LF line endings for this listing. This listing is fixed for A2/A3/B/C and must not be regenerated silently.

The local reproducibility entry point is `code/run.sh`, accompanied by external helper scripts. Its `a1` and `a2-inha` modes are a **reconstructed replay procedure** derived from the recorded Kaggle notebook cells, not a verbatim chronological transcript of Jupyter commands. Bash and Python syntax checks passed, and the current submission validator returned `✓ 02-hypseek`; a fresh, end-to-end Kaggle execution of the replay script has not yet been verified. The `a2-inha` mode is an explicit GPU operation and is not run by the default/help mode.

## A2 — reproducing the published numbers

The comparison source is Wang et al., *Learning Protein-Ligand Binding in Hyperbolic Space*, **Table 1, Section 5.2 (Virtual Screening)**, arXiv:2508.15480v2, https://arxiv.org/pdf/2508.15480. For **DUD-E (102 targets)**, the published HypSeek results are AUROC **0.9435**, BEDROC80.5 **0.7892**, and EF@1% **51.44**. For **LIT-PCBA (15 targets)**, the corresponding values are **0.6210**, **0.1196**, and **6.81**. These are benchmark-level values, not target-specific scores. The assignment's DUD-E EF@1% relative-gap requirement cannot yet be evaluated because the complete 102-target result has not been produced.

I used the author-shared screening checkpoint `checkpoint_avg_41-50_vs.pt` (SHA256 `d66859cd964e370df01d77697d517b7a5e52dbf821236a25622f326417c419d4`; 1,555,412,457 bytes), not the affinity-ranking checkpoint. Strict model loading succeeded with 619 state-dictionary keys and no missing or unexpected keys. The protein encoder is based on the `facebook/esm2_t12_35M_UR50D` model with cached snapshot revision `6fbf070e65b0b7291e7bbcd451118c216cff79d8`.

An **earlier A2.35 single-target GPU smoke run for DUD-E/inha** completed. Its results were 2,343 ligands, including 43 positives, AUROC **0.79949444**, BEDROC80.5 **0.58705643**, and EF@1% **36.32558140**. Additional measured enrichment factors were EF@0.5% **54.48837209**, EF@2% **20.86788718**, and EF@5% **11.54414663**. The independent scikit-learn AUROC check agreed with the original metric computation. That historical run recorded an inference interval of approximately **137.08 seconds** and PyTorch peak allocated memory of approximately **361.9 MiB**. Later A2.37/A2.38 runs have distinct runtime measurements (see pilot section below). These timing measurements **must not** be treated as a measured full-run wall-clock or GPU-hour budget.

The **six-target pilot** must **not** be compared directly with the published DUD-E mean EF@1% of 51.44 to claim a reproduction gap: the reference covers all 102 targets. A dataset inventory verified 102 DUD-E target directories and 101 distinct UniProt accessions. A2.37 and A2.38 evidence archives were reportedly downloaded, SHA256-checked, and ZIP-integrity-checked on Windows; their availability and content should be revalidated locally before incorporation into the final A2 submission. The previous runtime reset affected earlier unsaved artifacts, **not** these later backed-up pilots. The full 102-target per-target CSV, DUD-E macro summary, DEKOIS evaluation, and LIT-PCBA evaluation are pending. **No aggregate relative gap or A2 gate verdict is claimed.**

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

DUD-E target inventory and six distinct target evaluations have been recorded; DEKOIS and LIT-PCBA benchmark data and full reproduction results require further checks. The published benchmark-level mean must not be treated as the expected score of an individual target. For the affinity-ranking/FEP pathway, the public package used here does not provide the required benchmark result and edge CSV artifacts, so that task is not reported as reproduced. The A1 `wall_clock_hours = 0.0` and `gpu_hours = 0.0` fields reflect the environment-verification-only reporting convention, **not** a measured claim that setup consumed no elapsed time. Subsequent training and evaluation summaries will record actual measured wall-clock and GPU-hour values.

### A2.37–A2.38 DUD-E pilot, evidence, and GPU cost (updated 2026-10-25)

**Status: PARTIAL REPRODUCTION — 6/102 unique DUD-E targets completed, 96 remaining.**
The released **VS checkpoint** (`checkpoint_avg_41-50_vs.pt`), averaged over epochs 41–50, was used without training or weight updates. The 619/619 strict state-dict compatibility check passed. The metrics below were transcribed from previously verified A2.37/A2.38 pilot reports; **recheck each row against the original local evidence archives before making a submission claim**.

| Target | Ligands | AUROC | BEDROC80.5 | EF@1% | Run |
|---|---:|---:|---:|---:|---|
| inha | 2,343 | 0.799494438827 | 0.587056431044 | 36.325581395349 | A2.37; A2.38 equivalence pilot |
| ampc | 2,898 | 0.827777777778 | 0.214090426290 | 12.491379310345 | A2.37 |
| sahh | 3,512 | 0.995241316784 | 0.851876204292 | 48.003527336861 | A2.37 |
| fabp4 | 2,796 | 0.953515011261 | 0.667299274834 | 40.367781155015 | A2.37 |
| pur2 | 2,750 | 0.998333333333 | 0.944609940919 | 53.035714285714 | A2.37 |
| urok | 10,005 | 0.972554914629 | 0.850445032233 | 59.313348001467 | A2.38 |

The pilot covers **24,304 ligands across six unique targets**, with **1,409,232 ligands across 96 unevaluated DUD-E targets**, based on the 1,433,536-ligand benchmark inventory. The repeated INHA run is a numerical-equivalence check, **not** a seventh unique target. AUROC and EF@1% for INHA matched across A2.37/A2.38; this does not establish bit-for-bit identity of every intermediate array.

#### Execution measurements and provenance

- **A2.37:** Five individually evaluated targets; measured target wall-time sum **751.06 s** (inha 123.33 s, ampc 119.28 s, sahh 129.75 s, fabp4 185.51 s, pur2 193.19 s). These values are target measurements, not a complete GPU-hour budget.
- **A2.38:** Single-model-load wrapper reusing the frozen evaluator, one NVIDIA Tesla T4 (`CUDA_VISIBLE_DEVICES=0`). Model load **5.117 s** once. INHA evaluation **85.811 s**; UROK evaluation **557.152 s**. UROK ligand `tqdm` took about **301 s**; the other **~256 s** in the evaluation interval remain unprofiled. INHA equivalence checked AUROC and EF@1% across runs.
- All original A2.37 and A2.38 evidence was reported as saved in the Windows `25-10` backup folder and verified using SHA256 and ZIP integrity checks. The raw archives are **not included in this `REPORT.md`** or assumed to be Git-tracked.
- **A2.38 INHA evidence:** `a238_inha_20261024T190944521030Z_evidence.zip`, SHA256 `7034c4bf8992dfcb739e1680dfc1e6a2e3f40a3fca94b8d374b08f9cbcb5b9e2`.
- **A2.38 UROK evidence:** `a238_urok_20261024T190944521030Z_evidence.zip`, SHA256 `a0f1fc46cc786c7423291593c55ebe269d6bd1116b65f858106f302b4c740ee8`.
- **A2.37 evidence:** Five per-target ZIPs and a cost-estimation archive were previously checked on Windows. Before promotion to submission evidence, record and verify each exact filename and SHA256 from the local backup folder rather than reconstructing names.

#### Compute cost and next decision

An earlier **five-target-only** estimate used 97 remaining targets and 1,419,237 remaining ligands. Those figures are **superseded** by the A2.38 UROK result and must not be presented as the current outstanding workload. A refreshed full-benchmark cost cannot be considered reliable from six relatively small pilots or from a single UROK throughput measurement. Project GPU quota is distinct from the assignment's approval/notification threshold.

The **newer assignment snapshot** refers to advance notification near a 5 GPU-hour estimate; an older local copy referenced less than 1 GPU-hour. Confirmation from the course lead (`@kongwoang`) is pending. In the meantime, no further GPU-intensive experiment is planned. The externally instrumented A2.40 profiler passed offline tests and **12/12 source landmarks**, but **has not been run on GPU**.

**Final A2 gate: NOT EVALUATED.** The published DUD-E mean EF@1% of **51.44** must be compared only against a complete 102-target reproduction under the approved benchmark definition, not an average over these six targets. DEKOIS, LIT-PCBA, and A3 smoke training remain pending.
