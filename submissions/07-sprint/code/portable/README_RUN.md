# 07-sprint run package — checkpoint A (A2 scoring, A3 smoke train and one full epoch)

## Start it

Open `sprint_portable.ipynb` in Jupyter, set the **Config** cell (the only cell to edit), and run the
cells top to bottom (or `jupyter nbconvert --to notebook --execute --inplace sprint_portable.ipynb`
after editing it). Every other path is derived from the Config cell.

| Config | meaning |
|---|---|
| `WORK` | clone, venv, logs and `out/` (~20 GB) |
| `CACHE_DIR` | MERGED corpus, feature caches, SaProt weights, checkpoint (**≥ 120 GB**) |
| `TMP_DIR` | scratch for the external sort in the source checks (a few GB) |
| `GPU` | index of the one GPU to use; exported as `CUDA_VISIBLE_DEVICES` |
| `INTRO2DS` | checkout of branch `sub/07-sprint` of Intro2DS |
| `LITPCBA_TGZ` | the original `full_data.tgz` (release `litpcba-full-data`), sha256 `93467a5b…2b9a7d` |

## What it needs

- Linux, NVIDIA driver ≥ 525, one free GPU (an A5000 24 GB is plenty; the model is small).
- RAM: the ship-mode run reads all six MERGED TSVs into pandas (64.9 M negative rows); 32 GB+ is safe.
- Disk under `CACHE_DIR`: MERGED corpus 1.4 GB, Morgan cache 43.5 GB, SaProt cache 25.2 GB (apparent
  sizes; a compressing filesystem allocates far less for Morgan), SaProt weights 2.6 GB, LIT-PCBA
  per-target caches ~35 GB, checkpoints.
- `git`, `wget`, `unzip`, `tar`, and `python3.11` on PATH or network to fetch it with `uv`.
- Hosts reached: github.com (upstream clone, MMseqs2 release), pypi.org, huggingface.co (SaProt
  weights), drive.google.com via `gdown` (MERGED corpus, LIT-PCBA sequence dicts, released checkpoint).

## Steps, cost, and every point at which it stops

Measured on the lead's A5000 (2026-10-29) unless noted. Every bash cell runs under `set -eu` and
stops at the first failing command with a `STOP:` line saying why.

| cell | step | cost | marker / skip | stops when |
|---|---|---|---|---|
| 2 | record the machine | 1 s | — | the GPU index does not exist |
| 3 | venv from the A1 lockfile, apply `code/changes.diff` | 17 min first time, ~4 min after | venv and clone reused | upstream not at `ce5bc698`; diff does not apply; **`pip freeze` differs from the lockfile**; **torch does not see exactly one GPU** |
| 4 | MMseqs2 18-8cc5c | 3 s | binary reused | download fails |
| 5 | data | 2 min | `.download_complete`, `.extract_complete` | MERGED download incomplete; **`full_data.tgz` sha256 wrong**; `data/lit_pcba` is not exactly the 15 `targets.txt` directories; **checkpoint sha256 wrong** |
| 6 | `apply_variant.py --check-source` × 4 | 3 min | — (cheap, proves the data) | **any source digest does not match the manifest** |
| 7 | MERGED feature caches, once | 2 h 2 min | `merged_cache_complete.json` | an interrupted cache exists without the marker; record count wrong; `check` cannot read a record |
| 7b | move unpatched per-target SaProt caches aside | seconds | `.saprot_rebuilt_patched` | `featurizers.py` is not patched |
| 8 | **A2**: released checkpoint on LIT-PCBA | ~10 min | — | the run exits non-zero before 15 targets are scored; fewer than 15 target blocks parsed |
| 9 | **A3a**: 1 epoch on 36 targets, then reload | small | — | training or reload exits non-zero; no progress line to parse |
| 10 | **A3b**: 1 epoch on the full corpus (B recipe) | to be measured | — | training exits non-zero; no progress line to parse |
| 11 | frozen-file and diff check, pack `out/` | seconds | — | a frozen file other than the patched `featurizers.py` differs; checkout differs from upstream by more than `changes.diff` |

A2 is stopped on purpose: `run_and_stop.py` stops the run 120 s after it has seen `EF_0\.05:` once
per target (15), so it never trains on after scoring. A re-run is cheap: cells 3 → 7 skip on their
markers, so after a fix the sequence 3 → 7 → 7b → 8 → 9 → 10 costs minutes plus A3.

## What comes back

`$WORK/sprint07_out.tgz` (all of `out/`) and the executed notebook. In it:

- `out/timings.json` — one record per run step: step, start/end UTC, wall clock, GPU index, exit,
  and `nvidia-smi` for every GPU and process at start and end (the box is shared, so A3b steps/s is a
  lower bound when another job is on the GPU).
- `out/a2/per_target.csv`, `pcba_summary.json` (means vs Table 2), `saprot_patch_equivalence.json`
  (patched vs unpatched caches, byte for byte), `log.txt`, checkpoint sha256.
- `out/a3/smoke_timing.json`, `full_epoch_timing.json` (steps per epoch, steps/s, epoch wall clock),
  logs, checkpoint listings, subset definition.
- `out/env`, `out/data`, `out/cache`, `out/source_check` — the evidence for each guard above.

## Executed end to end?

Not as a whole. Cells 2–7 have run on the target machine (2026-10-29, both times), and cell 8 has run
up to the two upstream bugs this package now works around (`lmdb` double open, `.lmdb` key mismatch).
The fixes are checked inside the run itself: cell 8 compares the patched caches byte for byte with
the unpatched ones and the four targets scored before the patch with their earlier numbers. Cells 9
and 10 have not run anywhere: the Colab T4 available to me cannot hold the 72 GB MERGED caches.
