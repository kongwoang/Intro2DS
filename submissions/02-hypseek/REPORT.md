# HypSeek · 02-hypseek · Checkpoint A

21 December 2026. The final archive is closed. The DUD-E reproduction gate passes. The final successful A2 reproduction covers **198/198 targets (4,341,490 ligand records)**, with 1,188 metric comparisons matching the historical results within 1.5e-14. Measured wrapper wall time is 2.417254 hours and the attached-device allocation-time proxy is 4.834508 GPU-hours.

## Submission guide

Start with the three stage summaries. Final A2 results and resource measurements are distinguished from historical provenance; neither the historical partial intervals nor the superseded F4 measurement is added to the final A2 cost.

| Purpose | Files |
|---|---|
| A1 environment | [summary](A1_env/summary.json), [requirements](A1_env/requirements.txt) |
| A2 benchmark results | [summary](A2_reproduce/summary.json), [DUD-E](A2_reproduce/per_target_DUDE.csv), [DEKOIS](A2_reproduce/per_target_DEKOIS.csv), [LIT-PCBA](A2_reproduce/per_target_PCBA.csv) |
| Final A2 run evidence | [run summary](A2_reproduce/final_run_summary.json), [metric comparison](A2_reproduce/final_run_comparison.csv), [original archives](A2_reproduce/final_runs/) |
| Historical A2 provenance | [reconciliation](A2_reproduce/A2_PROVENANCE_RECONCILIATION.json), [intervals](A2_reproduce/recorded_intervals.csv), [historical DUD-E summary](A2_reproduce/historical_dude_70_summary.json) |
| A3 smoke | [summary](A3_smoke/summary.json), [checkpoint hash](A3_smoke/checkpoint_sha256.txt), [cost scenario](A3_smoke/cost_extrapolation.json) |
| Execution and verification | [runner](code/run.sh), [final commands](code/final_commands.txt), [evidence audit](code/check_evidence.py), [final run audit](code/check_final_runs.py), [frozen source list](code/frozen.sha256) |

The submission uses descriptive filenames. The original session IDs are retained in raw records, internal ZIP members and audit data to preserve provenance. The following outer archive names refer to the original, byte-identical evidence:

| Session ID | Archive |
|---|---|
| F83 | [DUD-E remaining 32](A2_reproduce/final_runs/dude_remaining_32_targets.zip) |
| F87 | [DUD-E remeasurement 70](A2_reproduce/final_runs/dude_remeasurement_70_targets.zip) |
| F85 | [DEKOIS 81](A2_reproduce/final_runs/dekois_81_targets.zip) |
| F861 | [LIT-PCBA 15](A2_reproduce/final_runs/lit_pcba_15_targets.zip) |

Historical command records and log excerpts may therefore show the old output filenames. The descriptive replay modes are aliases of the original session-code modes; their command dispatch and the archived runtime scripts are unchanged.

## A1 — environment


I reconstructed the HypSeek inference environment on Kaggle using an isolated Python 3.11.8 virtual environment created with `uv`. The recorded environment uses PyTorch 2.7.0+cu118 (CUDA runtime 11.8), NumPy 1.26.4, and version-pinned Python dependencies; the resolved environment contains 75 entries in `A1_env/requirements.txt`. This approach avoided reliance on Kaggle's default Python 3.13 environment and kept the project-specific dependencies separate. Both HypSeek (`65520f347ac98a2cf2d6f80c64873763211248cc`) and Uni-Core (`ace6fae1c8479a9751f2bb1e1d6e4047427bc134`) were checked out at fixed commits. No tracked upstream source files were modified.

The Kaggle environment reported **two NVIDIA Tesla T4 GPUs, each with 15,360 MiB of VRAM**, driver 580.178.04 (which reports CUDA 13.0 capability); PyTorch itself uses the CUDA 11.8 runtime. The single-target GPU smoke test used one GPU; the second GPU was not used for that inference. Import checks of HypSeek/Uni-Core and relevant dependencies passed. The A1 evidence is recorded in `A1_env/import_test.txt`, `nvidia-smi.txt`, `requirements.txt`, and `summary.json`. GPU allocation and usage must not be confused with the mere presence of two devices.

At checkpoint A, I froze 52 evaluation/model/data-loader source files in `code/frozen.sha256`, spanning HypSeek and Uni-Core. All 52 files passed `sha256sum -c` against the two pinned local repositories. The SHA256 of the **listing file itself** is `32225f5fcc427ef46881ba516ed956ae6485fb8cdf0a63a1d506fdf9859d2f4f`, and the same value is recorded in `A1_env/summary.json` as `code.frozen_sha256_file`. Git attributes preserve LF line endings for this listing. This listing is fixed for A2/A3/B/C and must not be regenerated silently.

The assignment notes that upstream test.sh uninstalls unimol to prioritize the checkout. This can change later import checks. GPU sharing beyond the visible devices was not documented.

A historical local preflight note, kept outside this submission, records source content digests consistent with the repository splits/MANIFEST.json. The original label files were outside this review package, so these digests were not remeasured here.

| Source | Groups | Content digest |
|---|---:|---|
| Blend | 26,748 | `9f9df3bbb40393a0e0952db324690ceeda67cd0be336fd72d68a54b9eab0ab5a` |
| PDBBind | 16,744 | `a59bd2161d1a2fd2cc430ab374fb76c33eb94f61109b6fbeafed9fecc64dcdd6` |

## A2 — reproduction

The assignment identifies [upstream issue 3](https://github.com/jianhuiwemi/HypSeek/issues/3) as the route to the author's screening weights. The paper, README and releases did not provide the download link. The reported VS artifact is checkpoint_avg_41-50_vs.pt, SHA256 `d66859cd964e370df01d77697d517b7a5e52dbf821236a25622f326417c419d4`. The filename describes averaging epochs 41–50. FEP remains blocked by missing official result_dG.csv and edge files and is excluded.

[Wang et al., AAAI 2026, Table 1](https://ojs.aaai.org/index.php/AAAI/article/download/37086/41048) reports DUD-E EF at 1% of 51.44 and LIT-PCBA BEDROC of 0.1196. The table omits DEKOIS. Macro means give each target equal weight. BEDROC uses alpha 80.5.

| Benchmark | Targets | Ligands | Active labels | Metric | Observed | Reference | Relative gap |
|---|---:|---:|---:|---|---:|---:|---:|
| DUD-E | 102 | 1,433,536 | 22,800 | EF@1% | 51.416371 | 51.44 | 0.04594% |
| DEKOIS 2.0 | 81 | 100,342 | 3,235 | EF@1% | 25.518577 | Unpublished | N/A |
| LIT-PCBA | 15 | 2,807,612 | 10,029 | BEDROC | 0.081709 | 0.1196 | 31.68125% |

DUD-E is the sole 10% gate. All 18 reported macro values agree with the exported CSVs within 1e-12. LIT-PCBA used processed records and evaluator labels. We retained the archived counts without deduplication. The archived evaluator reads the processed LMDB label field for each example. A check of all 15 saved binary label arrays confirmed the reported active and total counts. These counts follow the processed labels, without reassignment by SMILES membership. The original overlap resolution during preprocessing is unknown. The BEDROC discrepancy remains unresolved despite consistent aggregation.

The separate December INHA pilot reported 2,343 ligands, EF@1% 36.325581 and 27.868 s launcher wall time. Its scope is one target. It is excluded from historical campaign accounting.

## A3 — one-epoch smoke and cost scenarios

The source of the actual computation is the executed **Kaggle notebook K2.20-R cell 102 (zero-based; 103rd cell)**, archived without modification at `code/a3_training_notebook_cell.py`. K2.20-R used seed 1, one NVIDIA Tesla T4 (15,360 MiB), one epoch, a deterministic subset of 408 assay groups (213 Blend, 195 PDBBind), 244 microbatches, 122 Adam optimizer steps and 4,070 processed ligand instances; observed aggregate training loss per ligand = 0.8601456220378454, peak PyTorch allocated memory ≈ 6.2028 GiB. Model-state checkpoint SHA256 = `1a83283136a4ff764c3e9a729f79c9a496edd5e9abed7cd3bbec8d00ed47dd75`, 619 tensors and 518,505,996 bytes, was persisted on private Kaggle storage. The K2.21-A-R1 check reloads it strictly (619 tensor shapes/dtypes/values) and gives finite forward embeddings; see `A3_smoke/strict_reload_notebook_output.txt`.

**Cost measurement scope:** the saved notebook metadata records cell execution from 2026-11-18T07:26:19.946332+00:00 to 2026-11-18T07:28:12.402576+00:00, 112.456244 seconds = 0.031237846 hours. This includes setup/preflight, one training epoch and checkpoint capture. For the schema's `gpu_hours` number, the *one-T4 × entire cell duration* value of 0.031237846 GPU-hours is recorded **only as a conservative allocation-time proxy, not as directly metered GPU utilization time**. The training-only wall time and GPU-hours were **not** independently measured. The hardware baseline and executed cell should be consulted rather than treating this proxy as an observed run-cost meter.

**Extrapolation for future approval, not a prediction:** the label audit previously identified 18,316 eligible Blend groups and 16,744 PDBBind groups/records (total reference count 35,060), which has **not** been verified as the exact post-filter full native epoch membership. A simple one-T4, equal-cost-per-group hypothetical scenario yields

`B_50_epoch_hours = (112.456244 s / 3600) × (35060 / 408) × 50 = 134.22 h`, **not a reliable B budget**. This assumes 50 fixed epochs (the released `train.sh` sets `--max-epoch 50`; no early-stopping trigger was established). The extrapolation is highly uncertain because smoke uses batch 2 × accumulation 2, fixed LR 1e-4, FP16 autocast with FP32 parameters, while the released recipe uses 4 GPUs × batch 24 × update-frequency 1, a different effective batch and LR schedule; per-assay compute cost also varies with ligand count and crop length. Treat 134.22 h as an **illustrative single-T4 scaling scenario only**; it is not a maintainer-approved estimate and must not be directly transferred to 4-GPU B/C.

For each variant the split manifest lists 20,136 Blend records and 13,882 PDBBind records. Assuming the same Blend eligibility fraction (18,316/26,748) and counting PDBBind records once gives about 27,670 groups per variant. Applying 112.456244 / 3600 × 50 / 408 hours per group yields the following illustrative costs.

| Scenario | Single-T4 hours |
|---|---:|
| Released data | 134.22 |
| pocketaffdb_ligandish | 105.93 |
| pocketaffdb_ligandish_matched | 105.93 |

Equal file counts explain the equal estimates. Actual filtering and ligand distributions may differ. At 100% Blend retention, the same model gives 130.23 hours per variant. No additional training was performed. The smoke checkpoint contains model state only. Optimizer and RNG state are absent. Sequence quality and native training parity remain open.

## Changes to upstream code

The submitted changes.diff is empty. The frozen listing remains unchanged. The provenance review explains two archived PCBA file hash differences by line endings only. This finding covers test_task.py and three_hybrid_model.py only.

## Final A2 reproduction and resource measurement

The target scores were reproduced in four successful Kaggle sessions. The same released checkpoint and per-target processed input counts were used. All 396 LMDB hashes matched the CPU fingerprint for the selected reruns (the DUD-E preflight reads both files for all 102 targets in each session). F87 supplies the first 70 DUD-E targets and F83 the other 32; their IDs are disjoint. F87 replaces the earlier slow 70-target measurement for the final budget. All 198 per-target results agree with the archived values (maximum absolute metric difference 1.42e-14).

| Session | Targets | Wrapper wall hours | Attached GPU-hours proxy |
|---|---:|---:|---:|
| DUD-E remaining (F83) | 32 | 0.491881 | 0.983761 |
| DEKOIS (F85) | 81 | 0.074203 | 0.148406 |
| LIT-PCBA (F861) | 15 | 1.180701 | 2.361403 |
| DUD-E remeasurement (F87) | 70 | 0.670469 | 1.340938 |
| Total | 198 | 2.417254 | 4.834508 |

The reported GPU-hours cover the selected final successful reproduction of all 198 targets. They are computed as measured wrapper wall time multiplied by two attached Tesla T4 devices, including setup and verification within each wrapper. Preliminary and superseded runs, failed attempts, final ZIP creation, and notebook idle outside the measured intervals are excluded. Actual GPU utilization, platform billing, and total historical project time were not measured. Child command intervals are nested in wall time and are not added again.

F87 repeated the 70 F4 targets in 40.23 minutes versus 119.57 minutes in F4. The earlier evaluator time was 5,022.734 seconds versus 552.003 seconds in F87. This is an observed runtime difference; its exact cause cannot be determined without equivalent F4 telemetry. F87 includes 150 resource samples. Both original and new results are retained. The separate historical ledger covers 190 targets with partial elapsed intervals totaling 2.507369 hours; these figures are not used for the final budget.

### Evaluation implementation and command coverage

DUD-E uses the pinned native evaluator, FP16, seed 1 and the frozen internal batch size of 64 with eight loader workers (the parser batch-size argument is 256). For DEKOIS the existing native-API external runner loads the frozen model once, uses FP16, batch size 64 and zero loader workers. LIT-PCBA uses the memory-safe external runner with four original workers reduced to zero, FP16 and batch size 64. Compact protein embeddings avoid quadratic materialization, and local hash-verified LMDB copies keep the input unchanged. These external orchestration and loader choices are deviations from the upstream entrypoint. The model and metric/data-loader source files are not edited. The checkpoint selection and historical metric values are unchanged. The pinned A1 environment is the DUD-E runtime baseline; the native Kaggle DEKOIS and LIT-PCBA environments are recorded separately in their import and readiness logs.

The final successful A2 executions are reproduced separately using the following modes in fresh Kaggle GPU sessions. The archived Python scripts and control files are staged from the verified evidence ZIPs, and the wrapper launch commands match the recorded notebook calls. DUD-E uses the screening-full and VS checkpoint datasets. DEKOIS uses a242-dekois-official-lmdb-verified, the VS checkpoint and a242-esm2-uniprot-pinned-assets. LIT-PCBA uses screening-full, the VS checkpoint and a242-esm2-uniprot-pinned-assets. All datasets are under namchuc. Internet is used for setup. Each mode spends GPU quota.

| Mode | Scope |
|---|---|
| bash code/run.sh a2-dude-remaining | DUD-E 32 |
| bash code/run.sh a2-dekois | DEKOIS 81 |
| bash code/run.sh a2-lit-pcba | LIT-PCBA 15 |
| bash code/run.sh a2-dude-remeasurement | DUD-E 70 |

The modes are listed in original UTC session order. Use bash code/run.sh a2-final-record to view observed wrapper commands, recorded subprocess launches and chronological command intervals without launching GPU work. The four original archives also retain the underlying scripts and logs, including full DUD-E launcher shell transcripts. Historical A1 and earlier A2 command records remain partial and are preserved separately in code/command_record.md and code/additional_provenance.md. The executed A3 cell is archived in code/a3_training_notebook_cell.py. A1 and A3 historical replay coverage is unchanged.

## Remaining limitations

- LIT-PCBA BEDROC differs by 31.68125% from the paper (this benchmark is not the gated result). Tie-order sensitivity on the archived arrays gives macro BEDROC between 0.0817092124 and 0.0817092318, so tie ordering alone cannot explain the discrepancy. See A2_reproduce/PCBA_BEDROC_bounds.csv.
- The separate historical cost and command ledger remains incomplete. The final rerun supplies independent coverage; missing historical events remain unresolved. Per-target scores have not been altered.
- Archive checks establish internal integrity and consistency. The final-run archives contain compact logs and reports, including artifact hashes from the on-session checks; the large embedding arrays are retained outside Git. Actual total platform GPU allocation cannot be inferred from a wrapper interval. No B or C training was started.
- A3 scale-up remains an illustrative scenario, and native training parity and variant-specific costs remain uncertain.

## Offline verification

From the submission directory, run python3 code/check_evidence.py and python3 code/check_final_runs.py. Both use the standard library. The final audit verifies all four original archives, 198 unique benchmark-target pairs, input hash evidence, per-target counts, 1,188 metric comparisons, command intervals and resource accounting. An optional original F4 ZIP argument to check_evidence.py verifies the earlier measurement separately. These checks do not reload the model.
