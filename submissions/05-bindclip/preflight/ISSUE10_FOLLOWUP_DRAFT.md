# Draft follow-up to issue #10 — not posted

Checkpoint A is complete on one A100-SXM4-80GB, with the prescribed UniMol
hard-negative artifacts and Uni-Core revision. DUD-E AUROC is 0.78504439 versus
0.8014 (-2.0409%, gated); LIT-PCBA is 0.57759371 versus 0.5915 (-2.3510%, not
gated). All 117 per-target rows and the released checkpoint SHA256 are recorded.

Two distinct reproducibility findings need to stay separate:

1. **The package's profile/full comparison was too strict.** It demanded
   1e-10 agreement and stopped after the complete inference outputs had been
   saved. The profiled targets aa2ar and ADRB2 retained identical labels,
   all four EFs and top-1% membership. Maximum score differences were
   0.00048828125 and 0.000732421875, below unit-scale FP16 epsilon 0.0009765625.
   Complete geometry checks showed one conformer for all 32,010/312,418
   molecules, with every pocket below 511 non-hydrogen atoms. Separate CPU
   recovery verified original provenance, all target dumps, upstream macro
   means and BEDROC80.5 before retaining the original full-run numbers. No
   evaluation arithmetic, score, label, target order, seed or checkpoint was
   changed, no metric was rounded, and no scoring run was repeated to choose a
   result. Both receipts and the recovery helper are included for review. The
   internal cause of the small numerical differences remains undetermined.
2. **There is an upstream None-epoch seed problem.** The pinned
   `unimol/data/data_utils.py` hashes `(seed, *addl_seeds)`;
   `AffinityMolDataset`/cropping can supply epoch=None in inference. Three
   independent Linux Python 3.10 processes with PYTHONHASHSEED=42 produced
   seeds 53952, 708096 and 724160 for `(42, None, 0)`, while `(42, 1, 0)`
   consistently produced 136928. This can matter when a target actually needs
   conformer sampling or pocket cropping. It cannot explain a changed sampled
   geometry for either profiled target above. No seeding fix was applied and
   its effect over every target has not been measured.

The requested offline alpha comparison is also complete. Mean BEDROC at
80.5/85 is 0.43386630/0.43505304 for DUD-E and 0.07697041/0.07593488 for
LIT-PCBA. Moving to 85 does not recover the paper's BEDROC values; AUROC remains
the only gated metric. The processed files have 1,433,536/2,807,612 molecules
and 22,800/10,029 actual active labels; labels were not changed to match raw
dataset descriptions.

The smoke run used 512 groups / 2,028 records, completed one epoch and strictly
reloaded the checkpoint. Two initial FP16 overflows reduced loss scale 4→2→1;
9 optimizer updates completed from 11 nominal accumulated batches. Conservative
200-epoch estimates are 89.75 GPU-hours for B and 79.86 for each C arm, 249.47
GPU-hours total. They include startup, complete validation and checkpoint I/O
scaled from the small smoke process, so they are a budget estimate with stated
limitations. B/C have not started. Please review the numerical-consistency
handling and cost estimate with checkpoint A before approving any full arm.
