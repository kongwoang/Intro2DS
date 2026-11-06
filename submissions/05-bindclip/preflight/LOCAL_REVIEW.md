# Local artifact review — 2026-11-06

The supplied archive SHA256 is
`8bbee4789252d97d4330bb872e546ca506ebbe394ab95d4bdbf2ff020bf38b01`.
All 323 export-manifest and 35 bundle-manifest entries match. Archived files
were safely unpacked into .cache/evidence-a without running archived code.

Verified cloud A1/A2/A3 artifacts were copied byte-identically into their
submission directories. The actual cloud UPSTREAM/diff/command/frozen files
were imported; earlier preparation versions of replaced provenance files and
REPORT.md are retained in preflight/before-cloud-import/. The frozen listing
was not regenerated. REPORT.md was rewritten as a final factual narrative.
The original cloud report remains in the unchanged archive and extraction.

Independent recomputation of all six metrics and both BEDROC alphas on all
117 score arrays passed with NumPy 1.24.4 and RDKit 2022.09.5. Raw-array counts,
active labels, macro means, code hashes and seeds match the submitted summaries.
See checkpoint-a-review.json for exact values and the qualified cost estimate.

The 05-bindclip validator and check_handoff.py pass. The original applier and
validator regression tests also pass using check_windows_regressions.py,
which changes no source files: isolated child Python gets explicit UTF-8 and
external sort resolves to GNU sort. Native Windows sort does not accept the
streaming flags, and isolated Python ignores PYTHONUTF8; these initially
prevented those Linux-oriented tests from running directly on this laptop.

The local `validate_submission.py --all` separately flags 03-causalbind's
changes.diff checksum because its Windows working copy is CRLF. Its recorded
SHA256 equals both the LF-normalized content and committed Git blob. This is
outside 05-bindclip; no 03-causalbind file was modified.

Large checkpoint/LMDB binaries were not supplied in this archive, so only their
recorded fingerprint consistency and checkpoint write/reload logs were checked.
No further GPU run, issue, comment, PR, commit or push was performed during
this local review. The issue follow-up and PR descriptions are drafts only.
