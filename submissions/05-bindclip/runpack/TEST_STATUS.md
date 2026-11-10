# Preparation verification — 2026-11-06

Passed on the Windows control laptop, without model/GPU execution:

- Successful linux-64 dependency solve: 270 exact conda artifacts with build
  URLs and MD5; detailed SHA256 metadata is retained where the channel supplies
  it. Core versions are torch 2.0.1, CUDA 11.8, PyG 2.3.1, RDKit 2022.09.5.
- The three author-linked Drive folder inventories were read and explicit
  UniMol-negative/hard-negative file IDs and sizes recorded.
- Official initialization-weight sizes and published SHA256s were obtained
  from DP Technology's model metadata at a pinned revision.
- `git apply --check` accepts the three-hunk target-output diff at the pinned
  BindCLIP checkout. No patch was applied to that external checkout locally.
- AST comparison proves removing the new helper and its two calls restores
  the entire original task module AST. Existing numerical code is untouched.
- Ten CPU fixture tests: exact-target CSV aggregation and missing-target
  rejection; original train/evaluation arguments; path containment; failed-step
  bookkeeping; hash-verified marker reuse and corruption rejection; target
  CSV/NPZ serialization with unchanged arrays; real applier source-check,
  byte-preserving filtering and bad-source rejection.
- Regression checks also enforce MKL 2024.0.0 for legacy PyTorch and reject
  native conda dependency drift, which pip freeze alone cannot always detect.
- The Windows LMDB fixture test caps only its temporary LMDB map at 16MiB
  because Windows can reserve disk for the applier's 1TiB map. The bundled
  applier is unchanged; actual variants execute on Linux.
- Bash syntax, Python compilation and ZIP/bundle-integrity checks are performed
  by the packaging audit. See the adjacent preparation audit output.

Cloud setup was attempted and stopped at torch import: the initial MKL 2024.2.2
lock caused `undefined symbol: iJIT_NotifyEvent`. The corrected lock selects
MKL 2024.0.0 with matching BLAS libraries. No scoring or training ran. The
corrected import/install still requires a cloud retry.

The MKL-fixed cloud retry passed torch import and installed Uni-Core, then
pip-check correctly stopped on missing cmake/lit and a BioPandas looseversion
pin mismatch. The current lock adds looseversion 1.1.2; SHA256-locked pip
supplements provide cmake 3.27.9 and lit 16.0.6. A regression test checks those
supplementary package versions/hashes. Their cloud installation and the complete
model import remain pending the next retry.

Not completed: Linux pip-check, Uni-Core installation, model imports and PyG
CUDA operation, large release downloads and extraction,
real source/schema/digest check, profile/full evaluation, numerical reproduction
gate, offline BEDROC comparison on real scores, checkpoint writing/reloading,
full B/C training and merged-PR checks. These are explicit runtime stop points,
not completed tasks. The current study submission validator therefore still
reports an incomplete checkpoint; no placeholder summaries or CSVs are supplied.
