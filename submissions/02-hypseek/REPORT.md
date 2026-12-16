# HypSeek · 02-hypseek · Checkpoint A

16 December 2026. The DUD-E gate passes. A2 costs cover **190 of 198 targets**. The submitted 2.507369 hours represent recorded intervals only. The single-worker proxy is 2.507369 GPU-hours. Actual session totals are unknown. Command records are incomplete.

## A1 — environment


I reconstructed the HypSeek inference environment on Kaggle using an isolated Python 3.11.8 virtual environment created with `uv`. The recorded environment uses PyTorch 2.7.0+cu118 (CUDA runtime 11.8), NumPy 1.26.4, and version-pinned Python dependencies; the resolved environment contains 75 entries in `A1_env/requirements.txt`. This approach avoided reliance on Kaggle's default Python 3.13 environment and kept the project-specific dependencies separate. Both HypSeek (`65520f347ac98a2cf2d6f80c64873763211248cc`) and Uni-Core (`ace6fae1c8479a9751f2bb1e1d6e4047427bc134`) were checked out at fixed commits. No tracked upstream source files were modified.

The Kaggle environment reported **two NVIDIA Tesla T4 GPUs, each with 15,360 MiB of VRAM**, driver 580.178.04 (which reports CUDA 13.0 capability); PyTorch itself uses the CUDA 11.8 runtime. The single-target GPU smoke test used one GPU; the second GPU was not used for that inference. Import checks of HypSeek/Uni-Core and relevant dependencies passed. The A1 evidence is recorded in `A1_env/import_test.txt`, `nvidia-smi.txt`, `requirements.txt`, and `summary.json`. GPU allocation and usage must not be confused with the mere presence of two devices.

At checkpoint A, I froze 52 evaluation/model/data-loader source files in `code/frozen.sha256`, spanning HypSeek and Uni-Core. All 52 files passed `sha256sum -c` against the two pinned local repositories. The SHA256 of the **listing file itself** is `32225f5fcc427ef46881ba516ed956ae6485fb8cdf0a63a1d506fdf9859d2f4f`, and the same value is recorded in `A1_env/summary.json` as `code.frozen_sha256_file`. Git attributes preserve LF line endings for this listing. This listing is fixed for A2/A3/B/C and must not be regenerated silently.

The assignment notes that upstream test.sh uninstalls unimol to prioritize the checkout. This can change later import checks. GPU sharing beyond the visible devices was not documented.

The archived local preflight (a3_smoke_candidate/LOCAL_PREFLIGHT.md) records source content digests consistent with splits/MANIFEST.json. The original label files were outside this review package, so these digests were not remeasured here.

| Source | Groups | Content digest |
|---|---:|---|
| Blend | 26,748 | `9f9df3bbb40393a0e0952db324690ceeda67cd0be336fd72d68a54b9eab0ab5a` |
| PDBBind | 16,744 | `a59bd2161d1a2fd2cc430ab374fb76c33eb94f61109b6fbeafed9fecc64dcdd6` |

## A2 — reproduction

The assignment identifies [upstream issue 3](https://github.com/jianhuiwemi/HypSeek/issues/3) as the route to the author's screening weights. The paper, README and releases did not provide the download link. The reported VS artifact is checkpoint_avg_41-50_vs.pt, SHA256 `d66859cd964e370df01d77697d517b7a5e52dbf821236a25622f326417c419d4`. The filename describes averaging epochs 41–50. FEP remains blocked by missing official result_dG.csv and edge files and is excluded.

Reference values follow the assignment and archived summary attribution to Wang et al., Table 1, §5.2. Macro means give each target equal weight. BEDROC uses alpha 80.5.

| Benchmark | Targets | Ligands | Active labels | Metric | Observed | Reference | Relative gap |
|---|---:|---:|---:|---|---:|---:|---:|
| DUD-E | 102 | 1,433,536 | 22,800 | EF@1% | 51.416371 | 51.44 | 0.04594% |
| DEKOIS 2.0 | 81 | 100,342 | 3,235 | EF@1% | 25.518577 | Unpublished | N/A |
| LIT-PCBA | 15 | 2,807,612 | 10,029 | BEDROC | 0.081709 | 0.1196 | 31.68125% |

DUD-E is the sole 10% gate. All 18 reported macro values agree with the exported CSVs within 1e-12. LIT-PCBA used processed records and evaluator labels. We retained the archived counts without deduplication. The archived evaluator reads the processed LMDB label field for each example. A check of all 15 saved binary label arrays confirmed the reported active and total counts. These counts follow the processed labels, without reassignment by SMILES membership. The original overlap resolution during preprocessing is unknown. The BEDROC discrepancy remains unresolved despite consistent aggregation.

The separate December INHA pilot reported 2,343 ligands, EF@1% 36.325581 and 27.868 s launcher wall time. Its scope is one target. It is excluded from historical campaign accounting.

## A3 — one-epoch smoke and cost scenarios

The source of the actual computation is the executed **Kaggle notebook K2.20-R cell 102 (zero-based; 103rd cell)**, archived without modification at `code/a3_k2_20_r_notebook_cell.py`. K2.20-R used seed 1, one NVIDIA Tesla T4 (15,360 MiB), one epoch, a deterministic subset of 408 assay groups (213 Blend, 195 PDBBind), 244 microbatches, 122 Adam optimizer steps and 4,070 processed ligand instances; observed aggregate training loss per ligand = 0.8601456220378454, peak PyTorch allocated memory ≈ 6.2028 GiB. Model-state checkpoint SHA256 = `1a83283136a4ff764c3e9a729f79c9a496edd5e9abed7cd3bbec8d00ed47dd75`, 619 tensors and 518,505,996 bytes, was persisted on private Kaggle storage. The K2.21-A-R1 check reloads it strictly (619 tensor shapes/dtypes/values) and gives finite forward embeddings; see `A3_smoke/strict_reload_notebook_output.txt`.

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

## Problems

### Compute records

| Dataset | Targets covered | Recorded seconds | Timing boundary |
|---|---:|---:|---|
| DUD-E | 102/102 | 4032.639 | 89 R9 launches, four batch-2 target timers, one MK01 launch, five timed cells for the other eight targets |
| DEKOIS | 77/81 | 2762.698 | A242 cell 12, including launch and checks |
| LIT-PCBA | 11/15 | 2231.192 | Elapsed times from inference reports |

Each target belongs to at most one recorded interval. A235 cell 164 identifies the INHA, UROK and FNTA archives by digest. Cells 135, 140 and 163 produced those archives. Cells 166 and 168 cover AMPC and the next four targets. Cell 199 has no end event, so only the individual R9 launcher durations are used. No nested inference durations or separate pilot runs were added. See A2_reproduce/recorded_intervals.csv and A2_reproduce/A2_PROVENANCE_RECONCILIATION.json for sources and exclusions.

DEKOIS excludes 11betahsd1, 17betahsd1, a2a, cdk2. PCBA excludes ESR1_ago, ESR1_ant, PPARG, TP53. Missing intervals were left out without imputation. Wall time sums observed job intervals with different boundaries. GPU-hours multiply each interval by one assumed worker device. This convention includes setup within timed cells and excludes unrecorded setup, gaps and retries. Actual GPU utilization, attached-device billing and whole-session time cannot be recovered. Do not use this subtotal as a full-run budget. A1 records zero for verification with no separate setup timer.

### Command coverage

The executable replay in code/run.sh covers A1 and INHA. The command extracts in code/command_record.md preserve additional historical calls. A2 log.txt contains excerpts. CONTRACT rule 2 still requires actual commands in order. A3's executed cell is archived separately. The A2 environment uses the A1 baseline, seed 1 is documented in 81 DEKOIS records and the checkpoint hash appears in 123 reports. Full campaign coverage has not been established. Historical batch and worker settings require review. Pocket crop exposure above 256 atoms was not quantified in this package.
