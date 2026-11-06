Title: 05-bindclip: confirm evaluation alpha, epoch budget, and released FEP+ evaluator

Assignment: `assignments/05-bindclip.md`. Upstream commit:
`356ea5cedd41e04c28703a1a6ca30b3733d3af1d`.

Before spending GPU time, please clarify these discrepancies:

1. `unimol/tasks/drugclip.py:123` calls `CalcBEDROC(scores, 1, 80.5)`.
   The accessible author preprint, section 4.1 (Evaluation protocol), specifies
   BEDROC85. Should we retain 80.5, as the assignment requires, and document
   the mismatch? I have not changed any metric.
2. `bindclip.sh:19` sets `epoch=200`; its training command uses `--patience 2000`.
   Preprint Appendix A.7 specifies 100 epochs. Which epoch budget should the
   cost estimate and later training arms use?
3. `unimol/test.py:74` exposes only DUDE and PCBA. Searching tracked upstream
   Python files found no FEP+ / Kendall evaluation implementation. Where are
   the authors' FEP+ evaluation code, processed inputs, and numeric reference
   (table or section, rather than values read from a figure)?
4. The README installs `Uni-Core-main` without giving a revision or download
   link. Please confirm the intended Uni-Core revision for this study.

Sources: https://github.com/anjie-qiao/BindCLIP/tree/356ea5cedd41e04c28703a1a6ca30b3733d3af1d
and https://arxiv.org/html/2602.15236v1 (author preprint). The assigned ACM DOI
https://doi.org/10.1145/3770855.3819040 returned HTTP 403 through the available
web reader; I have not verified that its final text matches the preprint.

The main-results and ablation rows in preprint Tables 1 and 3 match the
UniMol hard-negative strategy, so I would use the `bindclip_unimol_ligandish`
and `bindclip_unimol_ligandish_matched` pair consistently.

No scoring, smoke training, B/C training, metric modification, or variant
construction has been performed. The local host is Windows with an RTX 4060
Laptop GPU (8 GiB); the requested environment is not yet installed. These are
preflight findings, not evidence of a failed numerical reproduction.
