# Report — ConGLUDe (id: 04-conglude)

Final archive status: **closed. A1 and A2 are done, and the A3 attempt is recorded as hardware-limited.** Everything up to and
including SB feature processing has executed. **No training step has completed on any machine**: the
smoke train, the checkpoint load-back, the resume test and the full epoch have never run to
completion anywhere. Kaggle ran out of writable disk before reaching them; the operator's RTX A5000
reached training and ran out of GPU memory on an idle card. The shipped configuration needs more
than 24 GB of VRAM, which is a measured fact now rather than a guess (*A3*). B and C have not
started.

**The one decision this report is asking to be signed off** is in *The batch decision* below: the
shipped batch sizes are kept and the run needs a card larger than 24 GB. Nothing else about A3 can
be settled without an epoch that has actually run.

---

## A1 — environment

A1 ran on a Kaggle notebook: Tesla T4 (driver 580.178.04), two GPUs visible, with GPU 0 pinned through `CUDA_VISIBLE_DEVICES=0` so that Lightning's `devices=auto` never starts DDP. Nothing else ran on that GPU.

The environment comes from the repository's own `setup_env.sh cu128`, unmodified: conda Python 3.11, torch 2.7.0+cu128, torch-geometric 2.8.1, rdkit 2024.03.5, then `pip install -e .`. Every pin resolved, so no version was moved. The lockfile is `A1_env/conda_explicit.txt` (the explicit conda list) together with `A1_env/requirements.txt` (pip freeze). `environment.yml` is included as well. `import_test.txt` shows `torch.cuda.is_available() = True`.

Three things on Kaggle needed handling outside the repository; none of them changes the code:

- `setup_env.sh` runs `conda env config vars set LD_LIBRARY_PATH=$CONDA_PREFIX/lib`. That *replaces* the variable on activation, and Kaggle locates the NVIDIA driver through it, so torch saw no GPU. The host paths are appended after activation.
- Kaggle exports `MPLBACKEND` set to an inline backend the env does not have, which breaks `import matplotlib` and therefore `conglude.model`. Kaggle also exports a `PYTHONPATH` pointing at its Python 3.13 packages. The first is set to `Agg` for every command and the second is unset.

`--check-source` on the released `LB_train_val/raw/smiles_files` passed: 4,492 files, 80,846,760 lines, digest `a81e17cbcfbace4b310e155c97121fb79ca0b2736b3d5177a702e5d979b949c8` (`A1_env/check_source.txt`). The zip matched the sheet's md5, `cfd25fcc9c275b994560b0a6d0dd1147`.

`code/frozen.sha256` lists 22 files: eval entry point, metric code, model, datamodule, data processing, benchmark configs and the released checkpoint. It was generated once, after the benchmark registration and before the streaming patch (see *Changes*), and it has never been regenerated. After the patch exactly one listed file no longer matches its recorded hash, `conglude/utils/data_processing.py`; `code/frozen_check_after_patch.txt` records that. This file builds *training* features. It is not on the evaluation path. It is in the listing only because the sheet says to err on listing too many. The patch and its equivalence proof are under *Changes*.

## A2 — reproducing the published numbers

The released checkpoint (`checkpoints/best_model`; sha256 listing in `A2_reproduce/checkpoint_sha256.txt`) was scored with the repository's `eval.py`, unmodified. DUD-E and LIT-PCBA were downloaded with `download_data.py --dataset_name vs`.

The reference metric was fixed before any number was computed: **AUROC**. The paper leads both of its virtual-screening tables with AUROC, and its significance test is on per-ligand AUCs. BEDROC was not usable as the reference: the paper (App. E) states α = 85, while the code uses **α = 80.5** (`metrics.py`, `CalcBEDROC(..., 1, 80.5)`). The gate is on LIT-PCBA, the benchmark in the paper's main text (Table 1). DUD-E appears only in the appendix (Table G2), so it is reported with its gap but does not gate.

| benchmark | metric | published (source) | reproduced | gap |
|---|---|---|---|---|
| **LIT-PCBA (gated)** | AUROC | 64.06 ± 3.25 (Table 1 = Table G1; median of 3 re-runs, MAD) | 65.65 | **+2.48 %** |
| DUD-E | AUROC | 81.29 ± 1.11 (Table G2; median of 3 re-runs, MAD) | 81.85 | +0.69 % |

The remaining metrics, against the same tables:

- LIT-PCBA: EF 0.5 % 15.54 vs 15.87; EF 1 % 12.21 vs 11.03; EF 5 % 4.57 vs 4.68.
- DUD-E: EF 0.5 % 38.88 vs 39.43; EF 1 % 31.80 vs 31.76; EF 5 % 10.83 vs 10.71.
- BEDROC (LIT-PCBA 0.123, DUD-E 0.494) is not comparable with the paper's, because the alpha differs.

`per_target_dude.csv` has 102 targets and `per_target_litpcba.csv` 15, as in the paper's Table C2.

- **EF columns.** On the test path the metric class runs with its defaults, so `ef_0.005`, `ef_0.01` and `ef_0.05` are filled. `ef_0.02` is not computed and is left empty.
- **Where the per-target values come from.** They are the file the metric class itself writes (`metrics/metrics.csv`), renamed to the contract's columns.
- **`n_actives` / `n_total`.** These were built outside the repository, as agreed on the issue: `code/make_per_target.py` counts the non-empty lines of the benchmark's `actives.txt` / `inactives.txt` and joins them on the `protein` column. For LIT-PCBA the metric class names each target by its first PDB id, so the join goes through `info/target2pdb.json`, the same file the processing code uses to group PDB ids into targets.

**Cost.** Scoring both benchmarks took **0.16 GPU-hours on a T4: 4,241,148 molecules at 0.14 ms per molecule**, about ten times below the sheet's 1.3 ms reference. This is a property of the architecture: each protein is encoded once, each ligand is an MLP over precomputed fingerprints and descriptors, and screening reduces to dot products between the two embeddings.

**Run-to-run variation of the evaluation itself.** An earlier Kaggle run, discarded for an unrelated reason (it carried a since-withdrawn edit to the metric class that only added two count columns), scored the same checkpoint at LIT-PCBA AUROC 0.65666 and DUD-E 0.81853. The run reported here gave 0.65651 and 0.81851. The difference comes from the metric class breaking score ties with an unseeded `torch.randperm`; see *Problems*.

## A3 — smoke train, and what the real runs will cost

**Not finished.** No training run exists yet. Here is what has been done and measured, and what is pending.

ConGLUDe trains on structure-based (SB) and ligand-based (LB) data jointly. The released recipe's training set is `SB_train` + `LB_train`, and its checkpoint is selected on the average validation BEDROC over `SB_val` and `LB_val`. SB therefore has to be processed before any training run.

SB processing turned out to be the hard part. Measured on Kaggle (T4, 4 vCPUs, 34 GB RAM):

| step | wall clock | note |
|---|---|---|
| fetch 23,553 RCSB files (32 threads) | 11–13 min | 24 not fetchable; list and date in the fetch report |
| parse them, `num_workers=8` | 50–56 min | the shipped `NUM_WORKERS = 64` was OOM-killed (SIGKILL) |
| ESM-2 features + graphs, shipped code | killed at 6,556 / 43,298 chains | all per-residue embeddings held in RAM; needs ~200 GB |
| ESM-2 features + graphs, streaming patch | ~8 complexes/s; stopped at 6,630 / 43,298 | Kaggle's disk filled; SB graphs alone are ~78 GB |

The streaming patch (see *Changes*) was approved on the issue. Its proof: the **shipped** code (a pristine checkout of the pinned commit) and the **patched** code each processed the first 300 SB PDB ids over the same fetched files. All **570 / 570 graphs are byte-identical**, as are `index2smiles.json` and `protein_sequences.fasta`. The killed shipped run wrote no graph before it died, so it left no output to compare against; this subset comparison stands in for it.

Kaggle cannot hold the training data — the SB graphs alone turned out to be **156 GB** once a machine
finished them, twice the 78 GB extrapolated from LB, plus 26 GB of processed LB per arm. The
remaining A3 work is therefore a run package (`code/a3_package/`: a papermill notebook, the driver
script and `README_RUN.md`), handed to the operator as id `ff099fb2` and executed by them on an RTX
A5000. `code/a3_package.sha256` lists what the vendored copy hashes to and why it is **not**
byte-identical to what was handed over: the operator's own hydra fix has since been folded into it.
Their run got through the environment build, `--check-source`, the frozen check, the patch and SB
processing, and then hit the two stops below.

### A 24 GB card is not enough, and that is measured

The operator ran the package on an RTX A5000. It got past the environment build, past `--check-source`,
past SB processing, and into training. Then, three times:

| attempt | GPU state | peak | died at |
|---|---|---|---|
| cuda13 | 5.0 GiB held by another job | 18.3 GiB | batch 0 |
| cuda13, `expandable_segments` | 5.0 GiB held by another job | 18.2 GiB | batch 0 |
| cuda12, **GPU idle at 1 MiB** | nothing else on it | **23.43 GiB of 23.55** | **batch 2 of 20** |

```
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 116.00 MiB.
GPU 0 has a total capacity of 23.55 GiB of which 114.62 MiB is free.
Including non-PyTorch memory, this process has 23.43 GiB memory in use.
  ... conglude/modules/vnegnn.py -> layer["pocket_to_residue"] -> EGNNLayer.propagate -> message_net
```

Two things follow, and both matter more than the failure itself. **The third attempt had the card to
itself** — idle at 1 MiB — so this is not contention: a 24 GB card cannot run the shipped
configuration, and the Kaggle T4 at 15 GB never could have. And **the three attempts died at
different batches and in different layers**, so the peak is set by the largest complex in a batch,
not by a fixed footprint: some batches fit and some do not. Full transcript, with its provenance, in
`A3_smoke/operator_a5000_report.md`.

### The batch decision

The choice was between dropping the SB batch and raising gradient accumulation to keep the effective
batch, and moving to a card that holds the shipped batch. **The decision is the bigger card: an
A100 80 GB, with the shipped batch sizes unchanged.** It applies identically to B and to both C arms.

Gradient accumulation is the cheaper answer and it is the one that was recommended, but it does not
preserve this recipe. `SB_virtual_screening_loss`, `protein_loss` and `pocket_ranking_loss` are all
`InfoNCELoss`, a cross-entropy over the batch's own similarity matrix — the negatives *are* the
batch's other members. The paper states the recipe in exactly those terms (App. D: "a batch size of
64 on structure-based data, resulting in 63 negative ligands per protein and vice versa through
in-batch negative sampling"). Eight micro-batches of 8 take their softmax over their own ligands
only, giving 7 negatives each instead of 63, so the accumulated gradient is **not** the gradient of a
batch of 64 — which is the one thing accumulation is normally relied on to guarantee. It is the right
tool when the loss is separable over examples, and these three losses are not. Lowering
`SB_train.batch_size` would also change `p_LB` in `PLDataModule.train_dataloader`, and with it the
SB/LB mixing and the 498 batches per epoch. That is a different recipe, and comparing a retrain under
it against a published number trained under the other would not be the measurement this study is for.

This also follows the constraint attached to the question: a batch may not be chosen by what fits on
the day, may not differ between arms, and may not come from length-capped or sorted batching. Since
the memory peak depends on the largest complex in a batch, every one of those would quietly change
what a batch contains. Keeping the shipped numbers and changing the hardware is the only one of the
options that leaves the recipe alone.

**Nothing is added to `code/changes.diff` for this decision, and that is the point of it** — the
justification is this section plus the OOM transcript, and the diff stays at the two hunks it had at
A2, unchanged across A2, B and C as CI requires. Had accumulation been taken, it would have needed a
hunk; declining it needs none.

What this costs: A3 cannot finish, and B and C cannot start, until a card larger than 24 GB is
available. **If no such card can be had, the honest options are to report checkpoint A as complete
except for the training proof and stop, or to accept a stated, identical change of recipe across all
three arms and say in every result that the published comparison no longer holds.** Picking the
batch to fit the card is the one thing that must not happen quietly. Each training run in the package
records the peak GPU memory it reached, so whatever card is used, the real requirement comes back
measured.

### The second stop: `logger=null` does not work with the pinned hydra

The assignment sheet asks for `logger=null` so that a training run cannot upload the resolved config,
variant name included, to whatever W&B workspace a machine happens to have. With hydra 1.3.2 — the
version pinned in this submission's own A1 lockfile — that override fails outright:

```
ValueError: Config group override must be a string or a list. Got NoneType
```

The package already retried with `~logger`, which gives Lightning's local default logger and sends
nothing to W&B, so the sheet's intent is met either way. But its retry condition only fired when the
log mentioned `LearningRateMonitor`, and this message does not. The operator widened the condition to
match this message too, and fixed the same override in the `compose()` call that counts the batches.
Per run-package policy they made both changes in a copy, `run_a3_vuw1.ipynb`, leaving the handed-over
original byte-identical.

**Both are folded into `code/a3_package/run_a3.ipynb`**: the widened condition in the training cell
and `~logger` in the batch-counting cell. It costs nothing to note that the `logger=null` override
came from the operator's own reply, so the bug was theirs before it was mine — it is recorded as a
problem regardless, because the next person to run this repository will hit it.

### One number is final

**498 training batches per epoch** (SB_train 24,818 groups at batch 64, LB_train 1,745 at batch 16;
validation 7 + 3 batches), from `count_train_batches` on the operator's third attempt, 263.6 s. It
reconciles with the group counts — 24,818/64 = 387.8 and 1,745/16 = 109.1, so 388 + 109 = 497, and
the dataloader's SB/LB mixing gives 498 — and it is the multiplier the whole B/C estimate needs. It
is measured rather than assumed, and it is the only number from the training path that exists.

### What checkpoint A actually cost

Rule 10, and it is worth saying plainly rather than leaving it to be noticed: **checkpoint A came to
8.8 wall-clock hours and 5.9 GPU-hours**, against the sheet's "under 1 GPU-hour total" guide.

| stage | wall clock | GPU-held | where measured |
|---|---|---|---|
| A1 | 1.54 h | 0.00 h | Kaggle, `A3_smoke/timings.json` |
| A2 | 0.49 h | 0.16 h | Kaggle, same file |
| A3, Kaggle | 2.82 h | 2.42 h | same file — SB processing and the two equivalence runs |
| A3, operator's A5000 | 6.03 h | 3.32 h | reported on the issue, not measured by me |

Almost all of it is **one-time SB feature processing** — ESM-2 over 43,298 chains into 156 GB of
graphs — and none of it is training or scoring. A2, the part the sheet budgets, was 0.16 GPU-hours,
about a tenth of the 1.3 ms/molecule reference. The SB tree is processed once, hashed, and reused
unchanged by B and by both C arms, because only the LB corpus differs between arms, so this is a cost
the expensive checkpoints do not repeat. The three OOMed training attempts are not in these figures:
they were not timed.

Per-step costs on the operator's A5000 (32 cores), against the Kaggle T4 reference, are tabulated in
`A3_smoke/operator_a5000_report.md`. Two of them are worth pulling out: the Zenodo download and the
SB processing were both **slower** on the A5000 than on the T4 (1 h 49 m against 38–45 min, and
3 h 15 m at `PROCESS_WORKERS=8`), which neither of us expected, and raising `PROCESS_WORKERS` on 32
cores is the obvious thing to try next.

What the package runs, with `seed=0`, the shipped config and the `~logger` fallback described above:

| step | status |
|---|---|
| environment from the A1 lockfile, with the `pip freeze` comparison and its abort | **ran**, passed |
| `--check-source` on the released LB tree | **ran**, passed |
| the frozen check and the streaming patch | **ran**, passed |
| SB processed once with the patched code, sha256 manifest of the tree (reused for B and both C arms) | **ran**, 156 GB |
| a 1-epoch smoke run on 20 batches | **never completed anywhere** — OOM at batch 2 |
| a load-back of the written checkpoint | never reached |
| a resume test (expected to show the resume does not resume) | never reached |
| the LB `processed/` regeneration for the arm `released`, with a manifest | never reached |
| one full epoch on the full corpus, for the per-epoch wall clock | **never completed anywhere** |

Every step records its wall clock together with the GPU index and an `nvidia-smi` snapshot, because
the machine is shared; the operator confirmed that satisfies run-package rule 8. The same honesty
statement heads `code/a3_package/README_RUN.md`, so nobody picks the package up believing its
training steps have ever run.

**What stops a run.** `max_epochs: 500` (`configs/trainer/default.yaml`) and `EarlyStopping(patience=50)` on `avg_val/virtual_screening/bedroc` (`configs/callbacks/default.yaml`), so the length of B is not known in advance. The paper (App. D) trained for 200–350 epochs with patience 100.

### The cost estimate for B and C — provisional, and here is exactly how provisional

The sheet asks for an extrapolation at A3 and says a careless guess gets a run blocked or wasted. No
epoch has run, so the honest version of this is a bounded estimate with its one weak input named.

**What is measured:** 498 training batches per epoch, from `count_train_batches` on the operator's
third attempt. **What is not:** the per-epoch wall clock. The only rate that exists is **0.24 it/s**,
read off the tqdm line of the run that OOMed two batches later — `Epoch 0: 10%| 2/20 [00:08<01:13,
0.24it/s]`. That rate covers **batches 0 and 1 only**, includes first-batch warm-up, and was measured
on a card sitting at 99.5 % of its memory, where the allocator is thrashing. It is the weakest number
in this report and nothing should be budgeted off it without saying so.

Taking it anyway: 498 × (1 / 0.24) ≈ 2,075 s ≈ **0.58 GPU-hours per epoch**.

| epochs | basis | GPU-hours per arm |
|---|---|---|
| 51 | the earliest an early stop can fire (patience 50 + 1) — the floor, not a forecast | ≈ 30 |
| 200 | the low end of the paper's own 200–350 (App. D) | ≈ 115 |
| 350 | the high end of the same | ≈ 202 |
| 500 | `max_epochs`, the cap — only if early stopping never fires | ≈ 288 |

Per arm that is `epochs × 0.58 + 0.16` GPU-hours, the 0.16 being one full test scoring, measured at
A2. **Three arms are needed** — B plus `conglude_ligandish` plus `conglude_ligandish_matched` — so at
the paper's 200 epochs the three come to roughly **350 GPU-hours**, and at the cap to about 870.
That spread is the honest answer to "what will this cost": the configuration's own stopping rule, not
the estimate, decides where in it the real number lands.

Two costs sit outside the table. **The LB `processed/` regeneration is once per arm and is
unmeasured** — it has never run, on any machine; the shipped LB tree is 23 GB and the SB tree took
3 h 15 m to build, so it is hours rather than minutes, and it is CPU- and GPU-bound in unknown
proportion. **SB processing is not in the table at all** because it happens once for all three arms
and has already been paid for at A3.

What would make this estimate real is one full epoch on the full corpus on a card that fits — which
is the last step the package runs, and the reason it is worth running before B is approved rather
than approving B off the line above.

## B — retrain on the released training data

Not started; it waits for checkpoint A to be merged.

## C — retrain on the supplied variants

Not started.

## Changes to upstream code

`code/changes.diff` has two hunks:

1. `configs/datamodule/test_datasets/test_datasets.yaml`: enable `dude` and `litpcba` and drop `default_vs`. As shipped, `eval.py` scores only a placeholder dataset; this registers the two benchmarks the sheet asks for (one of the two allowed kinds of edit).
2. `conglude/utils/data_processing.py`: streaming SB/LB processing, approved on the issue (option 2). `PDBGraphProcessor.process` now computes ESM-2 features, builds and saves each complex's graph, then releases its features. `get_graph` and the ESM-2 call are unchanged. The only effect is when things are written, so peak memory stays flat instead of growing to ~200 GB. The per-sequence feature cache moves to disk. `process()` now returns the list of processed protein ids instead of the list of graphs; no caller uses the return value. Equivalence: 570 / 570 graphs byte-identical against the shipped code (A3 above).

These are not repository changes but are part of how the commands ran:

- `code/run_process_data.py` runs `process_data.py` unchanged with `num_workers=8` instead of the hard-coded 64. That is an execution knob: joblib returns results in input order.
- SB's RCSB files were fetched in parallel beforehand, from the same URL and to the same file names that `download_pdb` uses.
- `code/a3_package/run_a3.ipynb` falls back from `logger=null` to `~logger`, with the operator's
  widened condition folded in. This is the package's own control flow, not a change to the
  repository: hydra 1.3.2 rejects the override the sheet asks for, and `~logger` is what satisfies
  its intent.

**What is deliberately *not* in `changes.diff`.** The OOM on a 24 GB card was the one thing that could
plausibly have earned a third hunk — a reduced `SB_train.batch_size` with raised gradient
accumulation. It is not there, by decision: accumulation does not preserve `InfoNCELoss`'s in-batch
negatives, so it would change the recipe rather than fit it to the card. The justification is *The
batch decision* above together with the transcript in `A3_smoke/operator_a5000_report.md`, and the
diff stays at the two hunks it had at A2, identical across A2, B and C as CI requires. Its sha256 is
`6ba97106491c7058e9c0d9a6c4c4e67cc161167bb5fd0a2c31e4948caf708706` in all three `summary.json`.

## Problems

- **The assignment sheet's EF cutoffs** said only EF@5 % is computed. That holds for train/val, but the test path uses the defaults `[0.005, 0.01, 0.05]`. Raised on the issue and corrected in the sheet.
- **BEDROC alpha.** The paper (App. E) states 85; the code uses 80.5. BEDROC numbers are not comparable across the two.
- **Early stopping.** The paper (App. D) states patience 100; the shipped `configs/callbacks/default.yaml` has 50. Runs use the shipped 50. A paper and its own released configuration disagree.
- **The published numbers** are the median of 3 training re-runs (LIT-PCBA MAD: AUROC 3.25, BEDROC 2.06, EF 1 % 1.81). Nothing says which of the three the released checkpoint is.
- **Evaluation is not seeded.** `eval.py` does not seed, and `VirtualScreeningMetrics` breaks score ties with `torch.randperm`, so two evaluations of the same checkpoint differ in the fourth decimal (A2).
- **A failed checkpoint load is silent.** `model.py` catches a failed weight load, prints `Unable to load ... weights.` and continues with random weights, so a broken checkpoint still produces numbers. The A2 log was checked for that message; it is absent.
- **`process_data.py` hard-codes 64 joblib workers** (`NUM_WORKERS`, and `LigandProcessor`'s default). That was OOM-killed on a 4-vCPU / 34 GB machine; 8 workers work. A shipped default that cannot run on ordinary hardware.
- **SB processing does not fit in memory as shipped.** It holds every chain's per-residue ESM-2 embeddings (L × 1280 float32) until all 43,298 chains are done, so it needs ~200 GB of RAM. Fixed by the streaming patch.
- **SB processing downloads 23,553 structures from RCSB at processing time.** 24 were not fetchable on 2026-10-28, and a later run could get different files. SB is processed once and reused across B and C for that reason.
- **`process_data.py` sets `OVERWRITE = False`.** Regenerating LB from new SMILES silently reuses an existing `processed/` unless it is moved aside first. The package does that.
- **`download_data.py`** reads each archive fully into RAM and deletes the zip after extraction, so a download cannot be md5-checked afterwards. The 7.86 GB LB archive was fetched separately and md5-checked, then extracted into the same layout.
- **LIT-PCBA naming.** The metric class names each LIT-PCBA target by its first PDB id, not by the target name used in the benchmark's own directories.
- **`setup_env.sh` replaces `LD_LIBRARY_PATH`** on activation (A1), which hides the NVIDIA driver on hosts that locate it through that variable.
- **The documented resume does not resume.** `train.py checkpoint_name=<dir>` only reloads the component weights when the model is constructed. `trainer.fit` gets no `ckpt_path`, so the epoch counter, optimizer, LR scheduler and early-stopping state all restart. The checkpoint directory also only ever holds the best epoch (`save_top_k=1`, `save_last=false`). Raised on the issue; the A3 package includes a resume test that will show it.
- **The shipped training config does not fit a 24 GB card** (A3 above): 23.43 GiB of 23.55 on an idle RTX A5000, OOM at batch 2 of 20 in `vnegnn` `pocket_to_residue`. The peak depends on the largest complex in a batch, so some batches fit and some do not.
- **`logger=null` fails outright with the pinned hydra 1.3.2**: `ValueError: Config group override must be a string or a list. Got NoneType`. The sheet asks for `logger=null`; runs fall back to `~logger`, which gives Lightning's local default logger and sends nothing to W&B.
- **`trainer.deterministic` is false upstream**, so two runs with the same seed are not bitwise identical. Not changed.
- **Kaggle's real writable disk** is far below the 1.1 TB its scratch volume reports. The streaming SB run hit "file write failed" at 6,630 / 43,298 complexes.
- **An earlier Kaggle run** applied, and later withdrew, a two-line edit to the metric class that added count columns (the issue asked for the counts to be built outside the repository). Its `frozen.sha256` and `changes.diff` were discarded; the listing in `code/` comes from the clean run.
