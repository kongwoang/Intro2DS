# VS-LeaKG — Group 6, Introduction to Data Science (IT4142E)

**A knowledge graph of virtual-screening benchmarks and model training sets.**

Virtual-screening models are published with the assurance that benchmark targets were excluded
from training. We built a graph to ask what that assurance actually removes, then retrained
models to measure what the remainder is worth. The headline result: an accession-only filter
removes the wrong protein, and after it runs, 22 % of DUD-E's actives still sit in the training
corpus — and removing them costs a real model up to **20.96 EF@1 % points** beyond what losing
the same volume of random data costs.

## Start here

| | |
|---|---|
| **Report (56 pp.)** | [`report/VS-LeaKG_report.pdf`](report/VS-LeaKG_report.pdf) |
| **Slides (24)** | [`report/VS-LeaKG_slides.pdf`](report/VS-LeaKG_slides.pdf) |
| **Graph construction and audit code** | [`kongwoang/VS-LeakKG_v5`](https://github.com/kongwoang/VS-LeakKG_v5) — separate repository |
| **This repository** | Seven model reproductions, the completed audit, and the team's archived retraining evidence |

The two repositories split by role. `VS-LeakKG_v5` builds the graph and runs the audit of
Chapter 4. This one takes the exclusion policies the graph produces, applies them to seven
published models, and records what each member found.

## Who did what

Seven members each evaluated a released checkpoint against the corresponding paper.
The project lead built the graph, developed the estimator and ran the LigUnity study.

| Member | Student ID | Model | Metric reproduced | ours | published | gap |
|---|---|---|---|---|---|---|
| Pham Cong Hoang | 202416698 | *lead; graph, estimator, LigUnity study* | — | — | — | — |
| Dang Anh Tu | 202400118 | DrugCLIP | DUD-E (102), AUROC | 0.8069 | 0.807 | **< 0.05 %** |
| Chu Duc Nam | 202400112 | HypSeek | DUD-E (102), EF@1 % | 51.416 | 51.44 | **−0.05 %** |
| Nguyen Ngoc Tuan Anh | 202416658 | CausalBind | DUD-E (102), EF@1 % | 47.688 | 47.69 | **≈ 0 %** |
| Nguyen Van Gia Bach | 202416665 | ConGLUDe | LIT-PCBA (15), AUROC | 0.6565 | 0.6406 | **+2.48 %** |
| Truong Tue Minh | 202416719 | BindCLIP | DUD-E (102), AUROC | 0.78504 | 0.8014 | **−2.04 %** |
| Truong Viet Hoang | 202400104 | DrugHash | DUD-E (102), BEDROC | 0.58365 | 0.5716 | **+2.11 %** |
| Nguyen Hoang Khoi | 202416710 | SPRINT | LIT-PCBA (15), AUROC | 0.72515 | 0.734 | **−1.21 %** |

All seven models passed the A2 reproduction check. Each model's selected metric was within
±10 % of the published value. The repository is now closed as a final archive of the evidence
produced by the team.

Each member also took one of the seven audit measurements of Chapter 4, and writing the report
and the slides was shared. The full split is in the report's *Member Contributions* table.

**Evidence per member.** The counts below include all files tracked by Git in each stage
directory, including `.gitkeep` placeholders.

| Submission | A1 env | A2 reproduce | A3 smoke | Issue | Branch |
|---|---|---|---|---|---|
| [`01-drugclip`](submissions/01-drugclip) | 5 files | 7 | 4 | [#1](../../issues/1) | `sub/01-drugclip` |
| [`02-hypseek`](submissions/02-hypseek) | 5 | 20 | 6 | [#2](../../issues/2) | `sub/02-hypseek` |
| [`03-causalbind`](submissions/03-causalbind) | 6 | 9 | 8 | [#3](../../issues/3) | `sub/03-causalbind` |
| [`04-conglude`](submissions/04-conglude) | 11 | 10 | 15 | [#4](../../issues/4) | `sub/04-conglude` |
| [`05-bindclip`](submissions/05-bindclip) | 7 | 262 | 4 | [#5](../../issues/5) | `sub/05-bindclip` |
| [`06-drughash`](submissions/06-drughash) | 4 | 6 | 9 | [#6](../../issues/6) | `sub/06-drughash` |
| [`07-sprint`](submissions/07-sprint) | 8 | 1 | 1 | [#7](../../issues/7) | `sub/07-sprint` |

**ConGLUDe.** Gia Bach completed A1 and A2. The [evaluation results](submissions/04-conglude/A2_reproduce/summary.json)
give an AUROC of 0.6565 on LIT-PCBA (the selected benchmark) and 0.8185 on DUD-E.
The [A3 run log](submissions/04-conglude/A3_smoke/operator_a5000_report.md) shows that the
24 GB RTX A5000 ran out of GPU memory during training. The [submission report](submissions/04-conglude/REPORT.md)
explains why the team kept the original batch sizes.

**SPRINT.** The [submission report](submissions/07-sprint/REPORT.md) records the A1 and A2
review and the A3 cost analysis. Its A2 and A3 directories contain `.gitkeep` placeholders
because the large run artifacts were not added to this repository.

## Three checkpoints, three reviews

The team reviewed each checkpoint in a pull request. The project is closed at the final
submitted evidence state. [PR #16](../../pull/16) records the ConGLUDe review and its archived
hardware result.

| | checkpoint | contents | cost | what it proves |
|---|---|---|---|---|
| **A** | environment, reproduce, smoke train | `A1_env/`, `A2_reproduce/`, `A3_smoke/` | target of <1 GPU-hour | the model runs, reproduces its paper, and the real runs can be costed |
| **B** | retrain from the released corpus | `B_retrain_released/` | full run | the baseline every variant is compared against |
| **C** | retrain on the supplied variants | `C_retrain_variants/` | full run | the measurement itself |

A step-C number means nothing without its step-B baseline, which is why B is a separate gate.
The rules each submission must satisfy are in [`CONTRACT.md`](CONTRACT.md); the run-package
format is in [`RUNPACK.md`](RUNPACK.md).

## Layout

```
assignments/     one sheet per model: what to run, what to record, how it is judged
splits/specs/    the exclusion-policy variants, as specifications rather than copied corpora
submissions/     one directory per member, following _TEMPLATE/
tools/           apply_variant.py, verify_spec.py — turn a spec into a training corpus
scripts/         submission validation, arm comparison, and their tests
report/          the report and slides, with LaTeX source
```

Variants ship as **specifications**, not as copied training data: a spec records which records to
drop and the checksum of the result, so a 7 GB corpus never enters the repository and a reviewer
can still verify that two people built the same thing. `tools/apply_variant.py` turns a spec into
the corpus; `tools/verify_spec.py` checks the result against the recorded checksum.

## Reproducing a number

Every submission carries a `summary.json` validated against
[`report_schema.json`](report_schema.json) by CI. To check one:

```bash
python scripts/validate_submission.py submissions/03-causalbind   # -> ✓ 03-causalbind
```

`scripts/compare_arms.py` does the same for a policy-versus-control pair once checkpoint C
exists. The report's own statistics are recomputed from per-target scores by
`report/src/scripts/`, which depend on nothing outside the Python standard library.

## Status

**Project complete.** The final archive contains seven A2 reproductions, five completed A3
smoke runs, the ConGLUDe hardware-limited A3 record, and the SPRINT A3 cost analysis. The
reports preserve the exact limits of each result. Checkpoint B and most checkpoint C runs are
not part of this archive, so no further run is implied by the repository. Section 6.5 of the
report presents preliminary CausalBind results for one policy. The project lead evaluated all
five policies on LigUnity.
