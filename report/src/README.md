# VS-LeaKG — final report, Introduction to Data Science (IT4142E)

LaTeX source for the report, together with the data and the scripts that regenerate every
number in it.

## Building

```bash
pdflatex report && bibtex report && pdflatex report && pdflatex report
```

Produces `report.pdf`, 55 pages. No packages outside a standard TeX Live installation.

## Structure

| file | contents |
|---|---|
| `report.tex` | preamble, title page, abstract, chapter inputs |
| `sections/00_ack.tex` | Acknowledgements |
| `sections/00_contrib.tex` | Member Contributions |
| `sections/01_intro.tex` | 1 Introduction |
| `sections/02_related.tex` | 2 Related Work |
| `sections/03_data.tex` | 3 Data and Graph Construction |
| `sections/04_audit.tex` | 4 Audit of Exclusion Practice |
| `sections/05_design.tex` | 5 Experimental Design |
| `sections/06_results.tex` | 6 Results |
| `sections/07_discussion.tex` | 7 Discussion |
| `sections/08_conclusion.tex` | 8 Conclusion and Future Work |
| `sections/A_appendix.tex` | Appendix A, Supplementary Material |
| `sections/contrib_tables.tex` | generated — see below |
| `fig2_data.tex` | the 102 per-target points of the ligand/pocket scatter |

## Scripts

All three use only the Python standard library and run under Python 3.9 or later.

```bash
python3 scripts/stats_pure.py          # every Lambda, interval, seed and correlation in Chapter 6
python3 scripts/sizecurve_pure.py      # the dose-response slope and the size-gap correction of A.6
python3 scripts/make_contributions.py  # regenerates sections/contrib_tables.tex
```

`stats_pure.py` and `sizecurve_pure.py` read `data/per_target_arms.csv` (one row per arm, test
set and target) and `data/post_filter_sizes.csv`. Neither reads the knowledge graph: the
separation is deliberate, so the measurement can be checked without rebuilding the
infrastructure it came from.

`make_contributions.py` holds the task list and the membership, and writes the table in
`sections/contrib_tables.tex`. It asserts that every task's percentages sum to 100 and that the
overall shares sum to 100, and fails loudly otherwise. Edit the task list in the script, never
the generated file.

## Data

| file | contents |
|---|---|
| `data/per_target_arms.csv` | per-target EF@1 %, BEDROC and AUROC for every trained arm and test set |
| `data/post_filter_sizes.csv` | records surviving the published filter, per arm |
| `data/clean_split_sizes.csv` | split sizes as generated, per policy |
| `data/predictor_protocol.txt` | the predictor protocol and the full output behind Table 6.5 |

The graph itself is not in this bundle. It is distributed as two tabular files with a manifest
recording their checksums, per-type counts and the reference-database releases used.
