# 05-bindclip: checkpoint A reproduction and smoke training

Reproduces the released BindCLIP hard-negative checkpoint on all 102 DUD-E and
15 LIT-PCBA targets using the pinned upstream evaluator, with an output-only
per-target/score-array patch and unchanged metric arithmetic. DUD-E AUROC
0.78504439 is -2.0409% from the preprint reference and passes the single gate;
LIT-PCBA AUROC 0.57759371 is -2.3510% and is reported without another gate.

A1 includes the exact Linux environment, successful model/CUDA imports,
released-source content verification and the unchanged 50-file frozen listing.
A3 trains one epoch on 512 groups / 2,028 records, writes a checkpoint and
strictly reloads it. The full recipe remains seed 42, batch 48 × accumulation 4,
200 epochs, best validation BEDROC and Uni-Core CUDA extensions off.

The report explicitly documents MKL/pip dependency repairs, the preprint/code
BEDROC-alpha discrepancy and both offline alpha calculations, the wrapper's
overly strict profile comparison and auditable CPU-only recovery, and the
separate upstream None-epoch seeding concern. No scoring was repeated to select
a favorable result. FEP+ remains out of scope as resolved in issue #10.

Conservative timing estimates: **89.75 GPU-hours for B; 79.86 for each C arm;
249.47 total** at 200 epochs. These extrapolate the full smoke process,
including fixed overhead, and are qualified in REPORT.md. No B/C run has begun.
Please assess that budget before merging; the merge is the contract's approval
gate for B. Checkpoint A itself used 0.809852 recorded GPU-hours.

Related maintainer decisions: #10. The report and included receipts describe
the new numerical-consistency and seeding findings for review; no further
issue or comment has been posted.

Validation: the 05-bindclip submission validator and handoff check pass.
Independent CPU recomputation using NumPy 1.24.4/RDKit 2022.09.5 matches all
117 saved targets: AUROC/EF errors zero, maximum BEDROC error 1.12e-16.
Archive/file manifests and summary/frozen/diff/seed consistency verify.
Unmodified applier/validator regression tests pass with explicit GNU sort and
UTF-8 adapters on Windows. Checkpoint binaries/LMDBs remain on the persistent
cloud volume; hashes, logs and reload evidence are submitted.
