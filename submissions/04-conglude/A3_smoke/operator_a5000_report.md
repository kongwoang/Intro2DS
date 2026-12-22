# Operator run of the A3 package on an RTX A5000 — as reported back

**This file is a transcription of the operator's reply on the 04-conglude issue, not output
produced on a machine I ran.** It is kept here because the numbers in it are the only measurements
that exist for the training path, and the whole B/C estimate rests on one of them. Everything
below is quoted or transcribed verbatim from that reply; nothing is reconstructed, and no number
in it was computed by me. Where the reply gave a number but not the underlying log, that is said.

Package handed over: `ff099fb2` (the run package in `../code/a3_package/`). The operator confirmed
the per-step `nvidia-smi` snapshot satisfies run-package rule 8.

## The three training attempts, and what they prove

| attempt | GPU state | peak | died at |
|---|---|---|---|
| cuda13 | 5.0 GiB held by another job | 18.3 GiB | batch 0 |
| cuda13, `expandable_segments` | 5.0 GiB held by another job | 18.2 GiB | batch 0 |
| cuda12, GPU idle at 1 MiB | nothing else on it | **23.43 GiB of 23.55** | **batch 2 of 20** |

```
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 116.00 MiB.
GPU 0 has a total capacity of 23.55 GiB of which 114.62 MiB is free.
Including non-PyTorch memory, this process has 23.43 GiB memory in use.
  ... conglude/modules/vnegnn.py -> layer["pocket_to_residue"] -> EGNNLayer.propagate -> message_net
Epoch 0:  10%|█         | 2/20 [00:08<01:13,  0.24it/s]
```

Two things follow, in the operator's own framing:

1. **A 24 GB card is not enough for the shipped config.** The third attempt had the GPU to itself —
   idle at 1 MiB — and still reached 23.43 GiB of 23.55. This is not contention. The Kaggle T4
   (15 GB) could never have run it either.
2. **The peak is set by the largest complex in a batch, not by a fixed footprint.** The three
   attempts died at different batches and in different layers of `vnegnn`. Some batches fit; some
   do not. That is why the batch cannot be chosen by what fits on the day (see `../REPORT.md`,
   *The batch decision*).

## `count_train_batches` — the one number that did come out

Passed on the third attempt, 263.6 s:

```
SB_train groups: 24818   batch_size: 64
LB_train groups:  1745   batch_size: 16
train batches per epoch: 498
val: 7 + 3 batches
```

498 batches per epoch is the multiplier the B/C estimate needs, and it is now measured rather than
assumed. It reconciles with the group counts: 24818/64 = 387.8 and 1745/16 = 109.1, so 388 + 109 =
497, and `PLDataModule.train_dataloader`'s SB/LB mixing gives 498.

## Per-step cost on the A5000 (32 cores), against the Kaggle T4 reference

| step | T4 reference (this submission) | A5000 (operator) |
|---|---|---|
| LB download (Zenodo) | 38–45 min | 1 h 49 m |
| SB RCSB fetch (32 threads) | 11–13 min | 9 m 57 s |
| SB parse + ESM-2 + graphs | ~2.4 h (did not finish) | 3 h 15 m at `PROCESS_WORKERS=8` |
| hash / re-verify the SB tree | — | 16 m 27 s / 14 m 40 s |
| environment from the A1 lockfile (conda + pip) | — | 2 m 7 s + 9 m 55 s |
| processed SB tree on disk | 78 GB (extrapolated from LB) | **156 GB (measured)** |

The operator noted that the Zenodo download and the SB processing were both *slower* on the A5000
than on the T4, which neither of us expected, and that `PROCESS_WORKERS=8` on 32 cores is the
obvious thing to raise next time.

## The second stop, and the fix the operator made

`logger=null` fails outright with hydra 1.3.2 — the version pinned in this submission's own A1
lockfile:

```
ValueError: Config group override must be a string or a list. Got NoneType
```

The package already retried with `~logger`, but its condition only fired when the log mentioned
`LearningRateMonitor`. The operator widened the condition to also match this message, and fixed the
same override in the `compose()` call that counts the batches. Per run-package policy the change was
made in a copy, `run_a3_vuw1.ipynb`, leaving the original byte-identical.

**Both changes are folded into `../code/a3_package/run_a3.ipynb`** — the widened condition in the
training cell, and `~logger` in the `compose()` call of the batch-counting cell. The operator
pointed out that the `logger=null` override came from their own issue reply, so the bug was theirs
before it was mine; it is recorded in `summary.json` `problems` either way, because the next person
to run this will hit it.

## What this run did *not* produce

- **No completed training step, anywhere.** The smoke train and the full epoch have never run to
  completion on any machine. `README_RUN.md` in the package says so in its first line.
- No `vram_<run>.csv` and no `train_runs.json` came back: the package writes those per training run,
  and no training run completed. The peak-memory figures above are from the operator's reply, not
  from those files.
- No per-epoch wall clock. The 0.24 it/s in the traceback covers batches 0–1 only, on a card at
  99.5 % of its memory. `../REPORT.md` uses it for a provisional estimate and says what is wrong
  with it.
