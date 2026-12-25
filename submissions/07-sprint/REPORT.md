# Report — SPRINT — Nguyen Hoang Khoi (id: 07-sprint)

The final archive is closed with the A1 and A2 evidence and the recorded A3 cost analysis.

Update this as you go. Short prose per section, not bullet soup: we read this, and it is where you
tell us things the JSON cannot.

---

## A1 — environment

Everything runs on Google Colab under a Google AI Pro plan. On that plan only a **Tesla T4 (15 GB)**
is selectable; A100, L4 and H100 require the Ultra plan, and there is no High-RAM option, so the
runtime has **12 GiB RAM** and about 71 GB free disk at start (113 GB total, 43 GB taken by the Colab
image). The GPU is not shared, but a runtime is reclaimed when the browser tab is idle or closed, and
`/content` is wiped with it. All outputs are therefore written to Google Drive as they are produced.

Colab now ships Python 3.13, and upstream pins `torch==2.4.1` and `scikit_learn==1.2.2`, which do not
support it. I used `uv` only to fetch a CPython 3.11 interpreter (3.11.18) and built a plain
`python -m venv` from it, then `pip install -e .` at upstream commit `ce5bc69`. Every pin resolved
as written; nothing had to be moved or dropped. The lockfile is `pip freeze` of that venv
(`A1_env/requirements.txt`, 237 lines). Later sessions rebuild the environment from that lockfile and
`diff` the new freeze against it; both later sessions were identical (`diff` exit 0).

The import test (`A1_env/import_test.txt`) gives torch 2.4.1+cu121, CUDA 12.1, `cuda.is_available()`
True on the T4. One thing does not match upstream's intent: the code imports `pytorch_lightning`
everywhere, but `pyproject.toml` pins only `lightning==2.4.0`, so `pytorch_lightning` is unpinned and
resolves to **2.6.6**. That is the Lightning the code actually runs on. MMseqs2 is the static release
`18-8cc5c` (commit `8cc5ce36…`), on PATH for `--similarity-threshold 0.9`.

**One pin changed after A1: `lmdb` 3.0.0 → 1.8.1.** `lmdb` is not pinned upstream either; it comes in
through `ml-pyxis`, and on 2026-10-24 it resolved to 3.0.0 (released 2026-10-02). The first A2 run, on
the lead's machine, failed 70 s in with `lmdb.Error: The environment
'data/MERGED/huge_data/smiles.lmdb' is already open in this process.` at `datamodules.py:1371`.
`train.py` calls `datamodule.setup()` itself (line 254), which opens `px.Reader` on both caches, and
`trainer.fit` then calls `setup()` again; py-lmdb 2.0.0 (2026-03-17) turned that second open from a
silent success into an error ("Duplicate environment path rejection"). 1.8.1 is the last release
before that change, so the code behaves as it did when it was written. The pin is the one hunk in
`code/changes.diff` (`pyproject.toml`) and the one line edited in `A1_env/requirements.txt`; no file
in `code/frozen.sha256` changes, and B and C use the same lockfile.

`code/frozen.sha256` lists 14 files: the whole `ultrafast/` evaluation path (`callbacks.py` with
`eval_pcba`, `utils.py` with `CalcAUC`/`CalcBEDROC`/`CalcEnrichment`, the featurizers, `datamodules.py`,
`model.py`, `modules.py`, `contrastive_loss.py`, `tdc_utils.py`, `saprot_utils.py`, `__init__.py`),
`train.py` (where the evaluation callback is attached), `targets.txt`, `data/download_pcba.sh` and
`configs/saprot_agg_config.yaml`. It was generated on Colab from a clean checkout
(`git status --porcelain` empty), not on Windows, so line endings are upstream's.

**Released training data.** `data/MERGED/huge_data/download.sh` fetched the corpus in 23 s (1.4 GB
unpacked). The positive file passes `apply_variant.py --check-source`: 574,754 rows, digest
`9d4c46c7abc2b00fa2ce630733007042eab0f15ba3095b73822ba79c3aff0866`. The same check on the negative file
(64,361,902 rows) was OOM-killed (exit 137) on 12 GiB, so I verified it with
`tools/verify_spec.py --stream-tsv` instead: SOURCE, COUNT and OUTPUT all PASS, digest
`7f8478af877727eff460dbfa87108567425c42a72da6f0ac84543102fb7d5cc5`. Both logs are in `A1_env/`. The
applier now streams large tables (`21a9b40`), so checkpoint C can build its files on this machine.

## A2 — reproducing the published numbers

**Gated metric, named before scoring and posted in issue #7:** LIT-PCBA mean **AUROC**, published
value **73.4**, from **Table 2 of arXiv 2411.15418v2**, row "SPRINT (16M)". It is the first column of
that table and the first metric named in the sentence that reports it ("outperform competitor methods
in AUROC, BEDROC (alpha = 0.85), and across all enrichment factor thresholds"). The abstract claims
"SOTA enrichment factors" without naming a threshold, so no single EF is the headline. The other
columns of the same row (BEDROC 12.3, EF 0.5 % 15.90, EF 1 % 10.78, EF 5 % 5.29) are reported with
their gaps below but not gated.

**What is scored.** The released checkpoint is `checkpoints/sprint.ckpt` from the Google Drive link in
`checkpoints/README.md`: 191,538,000 bytes, sha256
`c34e030f6ef7458d31d12c3c92fd6cc01ce49cd6ca40e319ec3541d2e50cc25f`. The callback's BEDROC uses
**alpha = 85.0** (`callbacks.py:131`), not 80.5; the paper writes "alpha = 0.85", which I take to be a
typo for 85. EF is computed only at 0.5, 1 and 5 %, so `ef_0.02` stays empty in `per_target.csv`.

**LIT-PCBA source.** Upstream's `data/download_pcba.sh` fetches
`http://drugdesign.unistra.fr/LIT-PCBA/Files/full_data.tgz`, which on 2026-10-27 redirects to a
**404**; the group's current page links `.../downloads/datasets/LIT-PCBA_full.tar.gz`, which also
fails (wget exit 8, 0 bytes). The script does not check for this and still prints "Download and
extraction completed." with exit 0, leaving `data/lit_pcba` with no target directories. The original
archive was supplied by the lead (`litpcba-full-data` release: 53,808,890 bytes, sha256
`93467a5b2a51d303ae7a5e84aa66aae7f371e0502adb006d24aa68905b2b9a7d`); my copy matches. Extracted the
way `download_pcba.sh` does, it gives exactly the 15 directories of `targets.txt`, with 10,033 actives
and 2,798,737 inactives, 2,808,770 lines in all. This is the **SMILES release**, not the preprocessed
LMDB form used elsewhere in the study (2,807,612 molecules); the two are not the same benchmark.

`eval_pcba` labels a molecule active when its SMILES is in the set read from `actives.smi`, so 120
lines of `inactives.smi` whose SMILES also appear among the actives are scored as actives: the
evaluator sees **10,153** actives, not 10,033 (for example ALDH1 7,168 → 7,199). `n_actives` in
`per_target.csv` is the count the evaluator used, produced by `count_pcba.py`, which reads the files
exactly as `eval_pcba` does.

**Result.** The run cannot fit on the Colab disk (see Problems), so the lead ran
`code/portable/sprint_portable.ipynb` on an institutional machine (RTX A5000 24 GB, 147 GB RAM,
1.9 TB free): all 15 targets scored in 804 s with the released checkpoint, before any optimizer step.
Mean over the 15 targets, from `pcba_summary.json`:

| | ours | paper | gap |
|---|---|---|---|
| **AUROC (gate)** | 72.515 | 73.4 | **−1.21 %** |
| BEDROC (alpha 85) | 11.057 | 12.3 | −10.1 % |
| EF 0.5 % | 13.709 | 15.90 | −13.78 % |
| EF 1 % | 9.541 | 10.78 | −11.5 % |
| EF 5 % | 5.129 | 5.29 | −3.04 % |

The gate passes (within 10 % relative). Three of the five metrics are outside 10 %, all in the same
direction: the **early-recognition metrics (BEDROC, EF 0.5 %, EF 1 %) are 10–14 % low while AUROC is
within 1.2 %**. The ranking quality overall matches the paper; its head does not. That is a different
statement from "reproduced" and is reported as a finding, not folded into the gate. A likely cause, not
tested: per-process nondeterminism in the evaluation path (conformer or pocket sampling seeded from
`hash(None)`), which changes which molecules land in the top 0.5 % and barely moves AUROC. An
experiment that would separate it: score one target twice in two processes and diff the per-target EF.

The patched SaProt featurizer was checked against every per-target cache built before the patch
(`saprot_patch_equivalence.json`): for every target the old and new key sets are equal and identical,
`max_abs_diff_nonidentical` is 0.0, and `only_old` / `only_new` are empty, so the patch changes nothing
for the sequences that already worked and adds only the sequences `prepare_string` truncates.
`means_agree_to_4dp` is true, and `training_step_before_first_pcba_block` is false: the numbers are the
released checkpoint's, before any training.

## A3 — smoke train, and what the real runs will cost

**Preprocessing before a single training step.** SPRINT featurises the whole MERGED corpus into two
LMDB caches before it trains or scores anything. Measured on the Colab T4 with upstream's own code on
samples and extrapolated (`code/colab_probe/probe_result.json`): the Morgan cache is 43.5 GB and
0.83 CPU-hours, the SaProt per-residue cache 25.3 GB and 3.18 T4-hours, plus 2.6 GB of SaProt weights —
about **4 hours and 72 GB**. On this corpus that is a cost of the architecture in its own right, of the
same order as training itself.

**The cache is arm-independent.** Both caches are built from `id_to_smiles.npy` and
`id_to_saprot_sequence.npy` only (`datamodules.py:1334-1338`, `1368-1369`); the variants replace only
the training TSVs. So one build serves A2, A3, B and both C variants, it is not part of the per-arm
cost, and it cannot be a source of difference between B and C. The portable notebook builds it once as
its own step (`build_cache.py`, with a record count check before it is marked complete) and skips it
afterwards.

**What is measured.** On the lead's machine the notebook runs (a) the smoke train: 1 epoch of
`--task merged --model-size large --ship-model --similarity-threshold 0.9 --replicate 0 --no-wandb`,
without `--eval-pcba`, on a subset, followed by a reload of `ship_model.ckpt` through upstream's own
`--epochs 0 --checkpoint` path; and (b) one real epoch of the same command on the full corpus, which gives
the epoch wall clock that B (15 epochs) and C are budgeted from. What stops a run is a fixed epoch count
(`--epochs 15`); there is no early stopping in the ship-model path.

**The first subset could not work.** The MERGED splits are protein-disjoint, so the 36 training
targets have no row in the val or test files: filtering all six TSVs on them left val and test empty
and torch's sampler raised `num_samples=0` 90 s in (the subset manifest showed 0 rows in all four val
and test files). `make_subset.py` now draws its targets per split: 36 from the training file and 8
each from the val and test files (same seed, every row of a drawn target kept, no target shared
between splits, and it refuses to write an empty file). `subset.json` records all three draws. This
is the lead's option (1); the script is ours, not upstream's, so `changes.diff` is unchanged.

**A3b, measured.** One real epoch on the full corpus: **11 h 22 m (11.37 h), 52,765 optimizer steps**,
one RTX A5000, exit 0; the checkpoint was written and reloaded through upstream's own path. After the
MMseqs2 0.9 filter the run trained on **854,117 positives and 80,681,824 negatives, 42 proteins
excluded**. Setup (MMseqs2, cache load) is minutes (A2's whole run was 804 s), so the epoch time
dominates and the bound is tight.

| | |
|---|---|
| one epoch, measured | 11.37 h |
| × 15 epochs (B, per arm) | ≈ 170 GPU-hours |
| B + two C arms | ≈ 510 GPU-hours ≈ 21 days of one A5000 |

**Caveats on this number.** (1) The card was shared: four other training runs were on the machine
for most of those 11 hours and other users hold 11–14 GB on every card, so 11.37 h is an **upper
bound**; the lead will re-time one epoch on a quiet card if 510 h is near a decision line.
(2) **All 15 epochs see the same negatives.** `MergedDataset.update_epoch_data()` is meant to redraw
the 3:1 negatives each epoch through `on_epoch_end`, but Lightning never calls a Dataset's
`on_epoch_end`, so the negatives are drawn once. 15 epochs are therefore 15 passes over one sample
of the negatives, which bears on whether 170 GPU-hours buys what the recipe intends and on what the
B and C arms actually compare. (3) The run had no progress bar (stdout is not a TTY when the cells
run as shell scripts), so `parse_train_log.py` originally wrote `"epochs": {}`; it now reads the step
count from the checkpoint name and the wall clock from the time footers, and reports steps/s as a
lower bound because the wall clock includes setup.

## B — retrain on the released training data

## C — retrain on the supplied variants

## Changes to upstream code

Two files, three hunks.

- `pyproject.toml`, one hunk: add `"lmdb==1.8.1",`. py-lmdb ≥ 2.0.0 raises on the second open of
  `smiles.lmdb` that `train.py`'s own double `datamodule.setup()` causes (A1 section); 1.8.1 is the
  last release before that guard. No code change.
- `ultrafast/featurizers.py`, two hunks of one fix: `write_to_disk` passes `seq_func` to
  `process_lmdb` (line 207), and `process_lmdb` applies it to the sequence list before hashing and
  featurising (after line 292). Without it the `.lmdb` cache is keyed and featurised by the raw
  sequence but looked up by `prepare_string(seq)` (`EmbedInMemoryDataset.__getitem__`,
  `datamodules.py:299`, then `featurizers.py:74`), so every sequence `prepare_string` changes raises
  `KeyError` (Problems). The `.h5` branch of the same function already applies `seq_func`
  (`featurizers.py:182`); the patch makes the `.lmdb` branch agree with the authors' own `.h5` path
  rather than inventing a convention. It is on the evaluation path and `featurizers.py` is in
  `code/frozen.sha256`; the listing is **left as generated at A1**, so that one file no longer matches
  it, and the notebook checks that it is the only one and that the checkout differs from upstream by
  exactly this diff. Equivalence: for every LIT-PCBA sequence `prepare_string` leaves unchanged (all
  but those longer than 2,046 characters), the patched SaProt cache must be byte-identical to the
  unpatched one, and the number of sequences the patch rekeys is the sum of `only_new` over targets
  in `out/a2/saprot_patch_equivalence.json` (`compare_saprot.py`), expected to be confined to MTORC1
  and PKM2 and at least 2 — a measured count, reported once the run is in. And the four targets the unpatched
  code scored (TP53, ADRB2, KAT2A, OPRK1) must give the same numbers. The same patched code runs at
  A2, B and C.

## Problems

- **The Colab disk is too small for SPRINT's feature caches, for scoring and for training alike.**
  SPRINT caches every feature as uncompressed float32 in LMDB before training or evaluating. Measured
  with upstream's own featurizer code on samples (`probe_cache.py`, result in
  `MyDrive/sprint/a2/probe_result.json`), a 2048-float Morgan vector costs **12.3 KB on disk, not
  8 KB**: LMDB stores each 8 KB value in three 4 KB overflow pages. That gives MERGED Morgan
  (3,529,822 SMILES, `featurizers.py:219`) **43.5 GB** and 0.83 h of CPU, MERGED SaProt per-residue
  (9,394 proteins, 4,926,970 residues, 5,125 B per residue, `featurizers.py:252`) **25.3 GB** and
  3.18 h of T4, plus 2.6 GB of SaProt weights: **71.4 GB before anything is trained or scored**,
  against 61.4 GB free on the Colab T4 runtime. The per-target LIT-PCBA caches
  (`data/lit_pcba/<target>/Morgan_features.lmdb`, also 12.3 KB per unique SMILES) are released as
  soon as the next target's featurizer is created and deleting one frees its space, so deleting each
  target after scoring would cap them at the largest target (≤ 4.5 GB) — but that cannot help while
  the MERGED caches alone do not fit. The earlier 79.8 GB estimate assumed 8 KB per molecule and was
  low. Raised in issue #7.
- **The released training pipeline opens its own feature cache twice in one process.** `train.py:254`
  calls `datamodule.setup()`, and `trainer.fit` calls it again, so `MergedDataModule.setup()` opens a
  second `px.Reader` on `data/MERGED/huge_data/smiles.lmdb` (`datamodules.py:1371`) while the first is
  still open (`teardown` is never reached in between). With today's py-lmdb that is
  `lmdb.Error: The environment 'data/MERGED/huge_data/smiles.lmdb' is already open in this process.`
  LMDB itself documents opening one environment twice in a process as unsupported; the old py-lmdb
  let it through. Worked around by pinning `lmdb==1.8.1`, not by changing the code.
- **The released LIT-PCBA evaluation cannot score MTORC1 or PKM2 through the `.lmdb` cache.**
  `eval_pcba` hard-codes `ext="lmdb"` (`callbacks.py:96-100`). `process_lmdb` writes the cache keyed by
  `md5(raw sequence)` and featurises the raw sequence (`featurizers.py:303`, `:314`), because
  `write_to_disk` drops `seq_func` on the `.lmdb` branch (`:207`); the lookup hashes
  `prepare_string(seq)` (`datamodules.py:299` → `featurizers.py:74`). `SaProtFeaturizer.prepare_string`
  slices to 2,046 characters (`featurizers.py:745-750`), so it changes only sequences **longer than
  2,046 characters** — at least MTORC1[1] (2,116) and PKM2[1] (2,058); the exact count comes from
  `compare_saprot.py` and is reported with the A2 result, not estimated. On the lead's machine the A2 run
  scored TP53, ADRB2, KAT2A and OPRK1 and then failed on MTORC1:
  `KeyError: '67442efb7717bf47842bb15e30ae84d2'` at `featurizers.py:74` (MTORC1[1], 2,116 characters,
  truncated to 2,046). The published Table 2 figure is a mean over all 15 targets, so without a fix
  it cannot be compared. Fixed in `code/changes.diff` (above).
- **`SaProtFeaturizer.prepare_string`'s guard and its slice use different units.** The guard
  `len(seq) > max_len - 2` fires above 1,022 characters, but the slice `seq[: max_len * 2 - 2]` keeps
  2,046 characters (`featurizers.py:748-749`). The structure-aware string holds one residue and one 3Di
  token per pair, so 1,024 tokens is 2,048 characters: the guard is in token units, the slice in
  characters. Between 1,023 and 2,046 characters nothing is truncated, and the effective limit is 1,023
  residue+3Di pairs. Not patched — it is off the gate and not what A2 measures — but it predicts which
  LIT-PCBA targets the `.lmdb` lookup bug above hits (those with a sequence over 2,046 characters),
  rather than leaving it as an observation. With the two BEDROC alphas, that is a third kind of
  inconsistency across the five models of this family.
- **A second silent filter on the same path.** `process_lmdb` drops every target sequence containing a
  digit before it builds the index (`featurizers.py:294-300`), which would produce the same `KeyError`
  with no message. It does not fire on LIT-PCBA; not changed.
- **Cache sizes: allocated vs apparent.** The cache `check` on the lead's machine gives `smiles.lmdb`
  43,475,419,136 B apparent / 4,593,524,736 B allocated and `SaProt_targets.lmdb` 25,248,763,904 B
  apparent / 28,921,012,224 B allocated, with 3,529,822 drug records (record 0: float32, 2048) and 9,394
  target records (record 0: float32, (377, 1280)). So the Colab projection (43.5 GB and 25.3 GB) is
  the true size; the 4.3 GB the lead first read is the compressed allocation of a 0/1-valued Morgan
  cache on a compressing filesystem. On an ext4 disk such as Colab's the caches need ~69 GB plus
  2.6 GB of weights, so Colab still does not fit.
- **LIT-PCBA is gone from both documented locations** and `download_pcba.sh` reports success anyway
  (above). Checked 2026-10-27.
- **`pytorch_lightning` is unpinned** while `lightning` is pinned; the code runs on
  pytorch-lightning 2.6.6.
- **The paper's BEDROC alpha (0.85) disagrees with the code (85.0).**
- **120 inactive lines duplicate an active SMILES** and are scored as actives (above).
- **`apply_variant.py --check-source` cannot hold the 64.4 M-row negative file in 12 GiB**; verified
  with `verify_spec.py --stream-tsv` instead (now fixed upstream of us in `21a9b40`).
- **Negatives are sampled once, not per epoch.** `MergedDataset.update_epoch_data()` is meant to
  redraw the 3:1 negatives each epoch through `on_epoch_end`, but Lightning never calls a Dataset's
  `on_epoch_end`, so every epoch sees the same negatives. Not changed.
- **An epoch is not 64.9 M rows.** Each epoch uses all positives plus 3 × as many sampled negatives
  (`neg_sample_ratio=3`, `datamodules.py:1172`), so its size is about 4 × the positive count, not the
  full negative table. A3 will measure it.
