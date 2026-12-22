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
| **This repository** | the eight-person study: one published model per member, reproduced and then retrained |

The two repositories split by role. `VS-LeakKG_v5` builds the graph and runs the audit of
Chapter 4. This one takes the exclusion policies the graph produces, applies them to seven
published models, and records what each member found.

## Who did what

Each member owns one published model and carried it from environment setup through reproduction
to the retraining variants. The assignment is the one in issues #1–#7, and each member's work is
on their own branch, merged here.

| Member | Student ID | Model | Submission | Issue | Branch |
|---|---|---|---|---|---|
| Pham Cong Hoang | 202416698 | *lead; graph, estimator, LigUnity study* | — | — | — |
| Dang Anh Tu | 202400118 | DrugCLIP | [`01-drugclip`](submissions/01-drugclip) | [#1](../../issues/1) | `sub/01-drugclip` |
| Chu Duc Nam | 202400112 | HypSeek | [`02-hypseek`](submissions/02-hypseek) | [#2](../../issues/2) | `sub/02-hypseek` |
| Nguyen Ngoc Tuan Anh | 202416658 | CausalBind | [`03-causalbind`](submissions/03-causalbind) | [#3](../../issues/3) | `sub/03-causalbind` |
| Nguyen Van Gia Bach | 202416665 | ConGLUDe | *in progress* | [#4](../../issues/4) | — |
| Truong Tue Minh | 202416719 | BindCLIP | [`05-bindclip`](submissions/05-bindclip) | [#5](../../issues/5) | `sub/05-bindclip` |
| Truong Viet Hoang | 202400104 | DrugHash | [`06-drughash`](submissions/06-drughash) | [#6](../../issues/6) | `sub/06-drughash` |
| Nguyen Hoang Khoi | 202416710 | SPRINT | [`07-sprint`](submissions/07-sprint) | [#7](../../issues/7) | `sub/07-sprint` |

Each member also took one of the seven audit measurements of Chapter 4; the report's
*Member Contributions* table lists those. Writing the report and the slides was shared.

## Three checkpoints, three reviews

Training runs cost real money and GPU time, so work is gated at three points. Each checkpoint is
one pull request, and a merged pull request is approval to start the next.

| | checkpoint | contents | cost | what it proves |
|---|---|---|---|---|
| **A** | environment, reproduce, smoke train | `A1_env/`, `A2_reproduce/`, `A3_smoke/` | under 1 GPU-hour | the model runs, reproduces its paper, and the real runs can be costed |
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
python scripts/validate_submission.py submissions/03-causalbind
python scripts/compare_arms.py submissions/03-causalbind/C_retrain_variants
```

The report's own statistics are recomputed from per-target scores by
`report/src/scripts/`, which depend on nothing outside the Python standard library.

## Status

Six of the seven models cleared checkpoint A within the semester, and ConGLUDe (04) is still
under way. CausalBind went furthest: it is the second model family reported in Section 6.5 of
the report, under one policy and marked preliminary there. The remaining five stop at
reproduction, which is the point of checkpoint A — it establishes that retraining *can* begin,
and that is where the semester ended.
