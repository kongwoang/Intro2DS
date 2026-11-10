BindCLIP prepared run sequence

1. setup: verify bundle manifest; clone BindCLIP and Uni-Core at pinned SHAs;
   apply only the target-dump patch; verify 50 evaluation-code checksums;
   install the explicit linux-64 environment, with Uni-Core CUDA extensions OFF.
2. download: released UniMol-negative train/validation, hard-negative checkpoint,
   DUD-E and processed LIT-PCBA; predecessor archive for dictionaries ONLY;
   official Uni-Mol initialization checkpoints. Check sizes, published hashes
   where provided, archive integrity, and record first-download SHA256 receipts.
3. prepare-data: validate archive layout and expected target counts; stage links,
   fingerprint input files, and run apply_variant.py --check-source.
4. a1: import unimol, verify CUDA/PyG, RDKit and exactly one visible GPU;
   export actual pip freeze, hardware output and source verification evidence.
5. profile: score one DUD-E and one LIT-PCBA target; estimate total A2 cost.
   Stop if projected A2 exceeds 5 GPU-hours.
6. a2: score all 102 + 15 targets. Check rows against the actual target set,
   compare profile scores with full-run scores, verify offline BEDROC80.5,
   recompute BEDROC85, and gate once on DUD-E AUROC against 0.8014.
7. smoke: only after A2 passes, one epoch on 512 ligand/pocket groups,
   with the complete released validation set; save and strictly reload the model.
   Write an explicitly qualified per-arm cost estimate for 200 epochs.
8. validate: assemble report and run the study validator. STOP for A review.

B and C require explicit separate commands and a verified merged prerequisite
PR. No rental, issue, comment, PR, merge or external notification is automated.

Already checked locally: the Linux dependency solve and exact package builds;
published release-folder names/sizes; official initialization-weight hashes;
print-only patch preparation. See TEST_STATUS.md for the latest local checks.

Not executed locally: Linux installation, model import/CUDA test, large artifact
download/extraction, actual source-LMDB verification, profiling, scoring, smoke,
retraining, full submission validation. These require the rented host/data.
