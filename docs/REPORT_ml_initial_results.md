# Initial results on applying ML models

**Course** IT4142E — Introduction to Data Science · **Topic** Benchmark contamination in machine-learning virtual screening · **Date** 10 November 2026

---

## 1. What we are applying ML to

Virtual screening (VS) ranks a library of molecules against a protein target. The published
state of the art is a set of contrastive neural models that embed proteins and ligands into one
space and rank by similarity. Our project asks a question about those models rather than proposing
another one:

> **How much of a published virtual-screening score survives when the training set no longer
> contains the answers to the benchmark?**

This gives the project two distinct machine-learning problems, and both have initial results. In the
vocabulary of Lecture 7, each is a triple (T, P, E):

| | **Layer 1 — applying published models** | **Layer 2 — our own model** |
|---|---|---|
| **T** | score a molecule library for one protein target and rank it | predict Λ, the leakage effect, for a target we have not retrained on |
| **P** | AUROC, BEDROC, enrichment factor at 0.5 / 1 / 2 / 5 % | Spearman correlation and MAE against a null, on held-out targets |
| **E** | 7 released checkpoints, 198 benchmark targets, 4.34 M molecules | 183 targets × 3 leakage channels = 549 rows, 17 features from a knowledge graph |

Layer 1 is supervised learning we did not train: we apply released models and measure them. Layer 2
is a supervised regression we did train, and it is the part that matches Lecture 7 most directly —
model choice, regularisation, overfitting, and a real generalisation test.

---

## 2. Layer 1 — seven published models, reproduced

Each model was rebuilt from its own locked environment, scored on the benchmarks its paper reports,
and compared against the number the paper states, on the metric the paper leads with. One metric per
model is designated the *gate* before scoring, and a reproduction more than 10 % away from it is
treated as not reproduced.

| | model | benchmark (targets) | gate metric | ours | published | gap |
|---|---|---|---|---:|---:|---:|
| 01 | DrugCLIP | DUD-E (102) | AUROC | 0.8069 | 0.807 | **< 0.05 %** |
| 02 | HypSeek | DUD-E (102) | EF@1 % | 51.416 | 51.44 | **−0.05 %** |
| 03 | CausalBind | DUD-E (102) | EF@1 % | 47.688 | 47.69 | **≈ 0 %** |
| 04 | ConGLUDe | LIT-PCBA (15) | AUROC | 0.6565 | 0.6406 | **+2.48 %** |
| 05 | BindCLIP | DUD-E (102) | AUROC | 0.78504 | 0.8014 | **−2.04 %** |
| 06 | DrugHash | DUD-E (102) | BEDROC | 0.58365 | 0.5716 | **+2.11 %** |
| 07 | SPRINT | LIT-PCBA (15) | AUROC | 0.72515 | 0.734 | **−1.21 %** |

**All seven reproduce inside 2.5 %.** That is the precondition for everything else: a leakage effect
measured on a model we cannot reproduce would be meaningless.

Scale, measured rather than assumed: DUD-E is 1,433,536 molecules, LIT-PCBA 2,807,612 and DEKOIS
100,342. Four independent timings put inference at **0.14, 0.66, 0.98 and 1.33 ms per molecule** on
one GPU; a fifth came out at 56 ms, which is 40× the others and is being re-measured as a defect
rather than accepted as a property.

Three findings came out of this stage that are not about our method at all, and they are the kind of
thing only a reproduction attempt surfaces:

- **A benchmark index file mislabels a target.** `dude.json` maps CSF1R to UniProt P11362, which is
  FGFR1; CSF1R is P07333. The file is used to *exclude* training data, so the error is a leakage
  channel inside the published filter.
- **LIT-PCBA overlaps its own split.** 120 molecules listed as inactive share a SMILES string with
  an active, and the released evaluators silently resolve that in favour of "active".
- **The evaluator is not deterministic.** Pocket cropping draws a random subset whenever a pocket
  exceeds 256 atoms, seeded from `hash((seed, epoch, index))` with `epoch = None` at inference time.
  `hash(None)` derives from an object address in CPython before 3.12, so `PYTHONHASHSEED` cannot pin
  it: two processes scoring the same checkpoint crop the same pocket differently. Verified directly —
  with `PYTHONHASHSEED=0`, `hash('abc')` is identical across processes while `hash(None)` is not.

---

## 3. Layer 2 — a model that predicts the leakage effect

### The quantity being predicted

For a benchmark target *T* and a leakage channel *R*, retrain the model twice and difference the
scores:

```
drop(T)    = m(T | full training set) − m(T | training set minus R-neighbours of T)
control(T) = m(T | full training set) − m(T | training set minus the same number of random rows)
Λ_R(T)     = drop(T) − control(T)
```

The control matters: removing rows costs performance whatever those rows were, so without it the
drop measures deletion, not leakage. Λ is the effect of removing *those* rows rather than *that many*
rows. Three channels are measured — `ligandish` (shared ligands), `pocket` (shared binding
pockets), `all` (both) — giving the dataset for the prediction task: **183 targets (102 DUD-E + 81
DEKOIS) × 3 channels = 549 rows**.

### Model, features, protocol

- **Features (17).** Corpus volume for the target's own accession and for its 90 % and 30 %
  sequence-identity clusters; number of pockets; degree in a pocket-similarity graph; structure
  entries; and ligand exposure — how many of the target's actives are in the training corpus before
  and after the published filter. Counts are `log1p`-transformed.
- **Model.** Ridge regression. With 17 features and 81–102 points per benchmark, an unregularised
  fit is not a defensible choice; this is Lecture 7's regularisation slide as an actual constraint
  rather than an illustration.
- **Protocol.** α is selected by leave-one-out *inside the training fold*, so no test target
  influences the hyper-parameter. Reported: leave-one-target-out within a benchmark, and then
  train-on-one-benchmark / test-on-the-other, which is the real generalisation test.

### Results

**Within benchmark, leave-one-target-out:**

| channel | Spearman | p | MAE vs null |
|---|---:|---:|---|
| DUD-E `all` | **+0.325** | 8.7 × 10⁻⁴ | 17.57 vs 19.43 ✔ |
| DEKOIS `all` | +0.261 | 1.9 × 10⁻² | 7.69 vs 8.07 ✔ |
| DUD-E `pocket` | +0.232 | 1.9 × 10⁻² | 18.05 vs 18.54 ✔ |
| DEKOIS `pocket` | +0.250 | 2.4 × 10⁻² | 7.68 vs 8.12 ✔ |
| DUD-E `ligandish` | −0.017 | 0.86 | 12.22 vs 12.22 ✘ |
| DEKOIS `ligandish` | −0.120 | 0.28 | 3.88 vs 3.80 ✘ |

**Across benchmarks (train on one, test on the other):**

| channel | Spearman | p | MAE vs train-median |
|---|---:|---:|---|
| `all`, DEKOIS → DUD-E | **+0.268** | 6.5 × 10⁻³ | 18.63 vs 20.53 ✔ |
| `all`, DUD-E → DEKOIS | +0.204 | 0.068 | 9.86 vs 11.14 ✔ |
| `pocket`, DEKOIS → DUD-E | +0.116 | 0.25 | **344.87** ✘ |

**Used as a ranking** (fit on DUD-E, rank DEKOIS, take the top 20 %):

| channel | overlap with the true top 16 | random | mean Λ in the predicted top | overall mean Λ |
|---|---:|---:|---:|---:|
| `all` | **7 / 16** | 3.2 | **+14.60** | +8.18 |
| `pocket` | 5 / 16 | 3.2 | +11.62 | +8.28 |
| `ligandish` | 1 / 16 | 3.2 | +2.38 | +2.72 |

### What this says, and what it does not

**It works as a ranking and fails as a point predictor.** Ranking transfers across benchmarks at
2.2× random, which is enough to choose which targets to audit. Point prediction is not usable: the
`pocket` cross-benchmark MAE of 344.87 is not a bug but extrapolation — ridge is asked for values
outside the range it was fitted on, and it obliges. The honest product is a ranking, and that is
what we claim.

**The strongest result is a negative one.** Λ_`all` and Λ_`pocket` correlate with the target's own
baseline score (+0.29 … +0.38) and with corpus volume, while Λ_`ligandish` correlates with neither.
So the *predictable* part of Λ is largely "how much this target had to lose" rather than "how much
this target leaked" — and Λ_`ligandish` being unpredictable from volume is exactly what an estimator
with both confounds subtracted out should look like. Three independent lines of evidence in this
project now point the same way.

**Feature engineering mattered, in a checkable way.** The single best feature for Λ_`all` on DUD-E is
the number of the target's actives that remain in the corpus *after* the published filter (+0.40,
and +0.35 after controlling for the number of actives). It dominates the same count *before* the
filter (+0.40 vs +0.16, whose partial correlation collapses to −0.03). What predicts leakage is the
exposure that survived the filter — which is what the model actually sees. We did not design that
test; it fell out of the feature comparison.

---

## 4. Measurement reliability: how much is the random seed?

A retraining experiment has a second source of uncertainty besides the spread across targets: the
training seed. We now have replicate arms and can quantify it. Each seed is compared against a
baseline trained with the *same* seed, so baseline noise does not enter the difference.

| benchmark | channel | seed 1 | seed 2 | difference |
|---|---|---|---|---:|
| DUD-E (n = 102) | `ligandish` | 8.95 [6.03, 12.09] | 6.84 [4.42, 9.33] | **−23.6 %** |
| | `pocket` | 20.29 [16.22, 24.45] | 20.54 [16.05, 25.31] | +1.2 % |
| | `all` | 20.96 [16.46, 25.65] | 20.14 [16.01, 24.52] | −3.9 % |
| DEKOIS (n = 81) | `ligandish` | 2.72 [1.60, 3.90] | 1.74 [0.56, 3.01] | **−36.0 %** |
| | `pocket` | 8.28 [6.19, 10.44] | 7.77 [5.75, 9.86] | −6.2 % |
| | `all` | 8.18 [6.09, 10.33] | 7.60 [5.62, 9.65] | −7.1 % |

Intervals are a bootstrap over targets. The sign of every effect replicates, which is the test that
matters most. But the channel with the most scientific content is also the least seed-stable:
`ligandish` moves by a quarter to a third between seeds while `pocket` and `all` move by 1–7 %. The
cause is scale rather than instability — the absolute seed noise is similar across channels
(0.2–1.0 EF@1 % points) while Λ_`ligandish` is only 2.7–9.0 against 8.2–21.0 for the others.

**Consequence, stated before it can be forgotten:** a bootstrap interval over targets is not the
whole uncertainty of this quantity, and a single seed is not enough to publish Λ_`ligandish` alone.
A third seed for that channel is training now.

---

## 5. Cost, because it determines what is possible

Everything in Layer 2 requires retraining a published model from scratch, twice per channel. These
are measured figures from our own runs, not estimates:

| | |
|---|---|
| one of our retrained arms (LigUnity, 98 M parameters, 50 epochs) | 7 h – 11 h 37 m on one RTX A5000 |
| arms trained so far | 18 — eight channel/control pairs plus two baselines, over two seeds; a third seed is in flight |
| scoring one arm on DUD-E / DEKOIS | 11–15 min / 1.5–2 min |
| one epoch of SPRINT on its full corpus (80.7 M negative rows, 52,765 steps) | **11 h 22 m** |
| → its full retrain at the released recipe of 15 epochs | ≈ 170 GPU-hours per arm, ≈ 510 for three |

This is why the study is organised as a staged handoff across seven people, with a cheap
reproduction gate before any expensive retrain: a budget mistake costs weeks of GPU time, so it is
made against a measured per-epoch figure rather than a guess.

---

## 6. Final archive status

The project archive is closed. The entries below describe what is present in this repository and
what remains a stated limitation of the evidence, rather than an open task.

| | |
|---|---|
| Reproduction (all 7 models) | **done**, all within 2.5 % |
| Leakage measurement, 3 channels, 2 seeds | **done** |
| Third seed for the headline channel | **not included in this archive** |
| Λ predictor (ridge, 17 features) | **done**, usable as a ranking |
| Full retrains by the seven collaborators (checkpoints B and C) | **not included in this archive** |
| Reader for the retrained arms (`scripts/compare_arms.py`) | **done**, with its own test suite in CI |

### Reproducing what is in this report

```
python tools/lam_resp.py          # Λ per target            -> outputs/lambda_per_target.parquet
python tools/lambda_features.py   # the 17 graph features   -> outputs/lambda_features.parquet
python tools/lambda_predict.py    # LOO, cross-benchmark, ranking
python tools/compare_arms.py --baseline baseline --arms ligandish,ligandish_matched --task DUDE
```

### Limitations we are not hiding

1. The cross-benchmark test has **two folds**. Every p-value there is weak, and one is 0.068.
2. 17 features against 81–102 points per benchmark. α is chosen inside the training fold, so there
   is no leakage into the test target, but the capacity is near its limit.
3. `pocket` and `all` correlate strongly per target (+0.52 / +0.74), so those rows are not
   independent evidence of each other.
4. Two seeds for most channels, three for one. The seed term is reported, not absorbed into the
   bootstrap interval.
5. The large-scale retrains that the method is ultimately about are outside this archive.
   Everything above is measured on our own retrained arms and on seven reproduced checkpoints.
