# DrugCLIP — 01-drugclip — Dang Anh Tu

This submission is archived with the final evidence available for DrugCLIP.

## A1 — environment

The recorded environment uses Python 3.9.19, PyTorch 1.12.1+cu113 and one NVIDIA GeForce RTX
3060 with 12 GB of memory. The resolved dependencies are in A1_env/requirements.txt. The
released training source digest is recorded in A1_env/summary.json.

The evaluation patch in code/changes.diff adds per-target metric output and disables gradient
tracking during evaluation. The patch is required to produce the contract CSVs and to avoid
retaining an autograd graph across targets. The frozen evaluation listing is
code/frozen.sha256.

## A2 — reproducing the published numbers

The released checkpoint_best.pt was scored on DUD-E and LIT-PCBA. DUD-E is the gated
benchmark, using AUROC as the paper's reported metric.

| benchmark | metric | published | reproduced | relative gap |
|---|---|---:|---:|---:|
| DUD-E, 102 targets | AUROC | 0.8070 | 0.80688 | −0.0145 % |
| LIT-PCBA, 15 targets | AUROC | — | 0.57166 | — |

The DUD-E result passes the ±10 % reproduction gate. The complete per-target dumps are
A2_reproduce/per_target.csv and A2_reproduce/per_target_pcba_normalized.csv.
The original LIT-PCBA export is retained as per_target_pcba.csv.

The archived A2 logs do not include an exact elapsed-time or checkpoint hash measurement. The
summary records an approximate 0.03 GPU-hour total and states this limitation explicitly.

## A3 — smoke train and cost evidence

The one-epoch smoke run used a 480-record subset, batch size 8 per device and update frequency 6.
It completed 10 updates in 40.6 seconds, reached validation, and wrote
save_smoke/checkpoint_best.pt. The archived log does not document a subsequent checkpoint
reload test. The final archive contains no B or C DrugCLIP training run.

## B — retrain on the released training data

No B run is included in the final archive.

## C — retrain on the supplied variants

No C run is included in the final archive.

## Changes to upstream code

- unimol/tasks/drugclip.py adds torch.no_grad() around the DUD-E and LIT-PCBA evaluation
  paths.
- The same file prints one contract-compatible per-target line for each benchmark.

## Problems and limits

- The archived A2 logs do not contain an exact wall-clock or GPU-hour total.
- The scored checkpoint's SHA256 was not recorded in the archived A2 materials.
- The original LIT-PCBA CSV has no active and total counts. The normalized copy keeps those
  fields empty rather than inventing counts.
- The repository is closed as a final evidence archive. Missing B and C runs are recorded as
  missing, rather than represented by fabricated results.
