![Two genes at once](banner.svg)

# Two genes at once: do deep models beat a simple sum?

Switch on gene A, and a cell changes. Switch on gene B, and it changes in another way. **But what happens if we switch on both?** Large deep-learning models try to predict it. The simplest guess needs no model at all: add the two single effects.

This repository compares seven deep models with that simple sum, on 122 pairs of genes that were really measured.

![Seven deep models against the sum](model_vs_sum.png)

*Each dot is one pair of genes. Left of the line, the sum was closer to the measurement; right of it, the model was. Figure 2 of the study.*

## What came out?

| Question | Answer |
|---|---|
| Does any of the seven models have a smaller average error than the sum? | No. The sum has 0.0092, the best model 0.0141 (mean squared error, smaller is better). |
| Does a model win at least sometimes? | Yes. The best one is closer for about 25 of 100 pairs. |
| Can we improve the sum without a deep model? | Yes. A small correction that only sees the single effects comes down to 0.0060. |
| Do the models know anything that this correction doesn't? | Nothing we could measure in the main comparison. In a stricter one, where both learn from fewer pairs, three of six models added something: about 2 to 6 percent. |

**How far does this go?** It's one data set, one kind of cell, and predictions that the makers of the benchmark had already published. No model was trained again here. So it says nothing about all such models, or about other cells.

## The study

> **Deep-model predictions do not improve on model-free corrections of the additive expectation on a
> CRISPRa double-perturbation benchmark** (P. Awasthi; submitted).

All analyses operate on **publicly deposited, archived prediction artifacts** (Ahlmann-Eltze et al.,
Nature Methods 2025; Zenodo record 16092690). No model is trained or retrained and no new experimental
data are generated.

**Archived release:** v1.2.5 — Zenodo DOI (all versions): [10.5281/zenodo.24721958](https://doi.org/10.5281/zenodo.24721958); v1.2.0: [10.5281/zenodo.24721959](https://doi.org/10.5281/zenodo.24721959)

Everything below is for people who'd like to check or repeat the analysis.

---

## What the study does

For a double perturbation AB with measured singles A, B and control,

```
Y_add = Y_A + Y_B - Y_ctrl        additive expectation
R     = Y_AB - Y_add              non-additive residual      MSE(additive)  == mean(R^2)
T     = Y_AB - Y_ctrl             total response             MSE(no-change) == mean(T^2)
```

The code (i) evaluates seven deep models against four estimands (overall error, control-relative
response, residual-error reduction, residual-shape agreement) with null references; (ii) fits a
corrector that uses only single-perturbation-derived features (C3) and a matched corrector that also
receives one model's predictions (C1), to bound the information the model adds; and (iii) runs
stricter dependence and sensitivity controls. C3 and C1 are diagnostics, not deployable predictors.
The statistical unit is the perturbation (n = 122), each averaged over the splits in which it was
held out.

## Repository layout

```
README.md  LICENSE (MIT)  CITATION.cff  .zenodo.json  requirements.txt  environment.yml  environment_R.yml  SYSTEM.md
data/README.md                       how to obtain and convert the primary archive (not redistributed)
evaluation/                          metric harness used by p3b/p5 (perturb_eval; tests in evaluation/tests)
experiments/stage1/                  R: reference reproduction of the benchmark classifier; archive conversion
experiments/p3b/                     interaction / synergy detection                -> outputs/*.csv
experiments/p5/                     prediction reliability                         -> outputs/*.csv
experiments/p3a/                     perturbation efficiency (+ Replogle proxy)     -> outputs/*.csv
experiments/p3a_breadth/             response breadth                               -> outputs/*.csv
experiments/p4_conditional/          residual decomposition, quintiles, gene split  -> outputs/*.csv
src/run_metric_robustness.py         metric robustness across E1-E4                 -> results/metric_robustness/
analysis/sufficiency/                Section 3.9: C3, C1, scale corrections, nulls  -> results/sufficiency/
figures/                             figure scripts                                 -> results/figures/
tables/make_table2_and_supp.py       legacy table helper (v1.0.0 manuscript)
audits/                              legacy numerical audit of the v1.0.0 manuscript; reference checks
configs/                             run configurations, seeds, pre-registration
provenance/                          dataset manifests, checksums, verified reference metadata
```

Derived tables (all CSV/JSON outputs) are committed, so every figure can be regenerated without the
primary archive. Large intermediates (`*.parquet`, `results/sufficiency/_cache.npz`) are regenerated.

## Inputs

| Input | Where it comes from | Used by |
|---|---|---|
| `double_perturbation_results_predictions.RDS`, `..._parameters.RDS` | Zenodo 16092690 (md5 in `data/README.md`) | `experiments/stage1/convert_predictions.R` |
| `data/ahlmann_eltze/ground_truth_wide.tsv.gz`, `model_predictions_heldout.tsv.gz` | produced by `convert_predictions.R` | `analysis/sufficiency/*`, `experiments/p3b/run_p3b.py` |
| `experiments/p3b/outputs/analysis_table.parquet` (2 790 000 rows) | produced by `run_p3b.py` | p3a, p3a_breadth, p4, metric robustness |
| `replogle_k562_essential.zip` (optional) | Harvard Dataverse datafile 7458695 | `experiments/p3a/inspect_replogle.py` only |

The data directory can be overridden for the Section 3.9 analyses with `PERTURB_DATA=/path/to/ahlmann_eltze`.

## Running the pipeline

Run every command from the repository root.

```bash
conda env create -f environment.yml && conda activate paper1-perturbation-eval
# (R only for the reference classifier / archive conversion)
conda env create -f environment_R.yml

bash scripts/run_all.sh
```

`scripts/run_all.sh` runs, in order: archive-dependent experiments (p3b, p5, p3a, p3a_breadth, p4),
the descriptive residual biology of Section 3.3, metric robustness, the Section 3.9 analyses (`matched.py` -> `genecontrol.py` -> `consolidate.py` ->
`attacks.py` -> `sensitivity.py`) and all figure scripts. Approximate CPU runtimes on one workstation:
p4 1.5 min; residual_biology 1 min; metric robustness < 1 min; matched 9 min; genecontrol 25-30 min; consolidate 2 min;
attacks 3 min; sensitivity < 1 min.

## Script -> output -> manuscript map

| Manuscript item | Script | Output |
|---|---|---|
| Table 1, Fig. 1 (identities, residual summary) | `experiments/p4_conditional/run_p4.py`; `figures/make_figure1_v2.py` | `experiments/p4_conditional/outputs/identity_check.csv`, `residual_summary.csv`, `residual_vs_magnitude.csv`; `results/figures/Figure1_*` |
| Table 2, Fig. 2 | `run_p4.py`; `analysis/sufficiency/consolidate.py`; `figures/make_paper_figures.py` | `residual_bootstrap.csv` (MSE, advantage), `results/sufficiency/table_S1_sufficiency.csv` (95% CI, shared with Table S1), `residual_partial_correlation.csv`, `residual_per_seed.csv`; `Figure2_*` |
| Section 3.3 (sub-additivity slope, residual concentration over genes and doubles) | `analysis/biology/residual_biology.py` | `results/biology/residual_biology_summary.json`, `slope_per_double.csv`, `top_genes.csv`, `top_doubles.csv` |
| Supplementary Results S11, Tables S18–S20 (bounds, prediction streams, erythroid sensitivity) | `analysis/sufficiency/consolidate.py`; `analysis/robustness/detection_streams_concentration.py` | `results/sufficiency/table_S2_commonality.csv`, `table_S12_equal_information.csv`, `table_S10b_gene_disjoint_nulls.csv`; `results/robustness/prauc_bootstrap.csv`, `stream_characterisation.csv`, `stream_scbert_uce_agreement.json`, `erythroid_sensitivity.csv` |
| Section 3.5 retrieval metrics, Table S21 | `analysis/robustness/retrieval_metrics.py` | `results/robustness/retrieval_metrics.csv`, `retrieval_per_unit.csv` |
| Table 3, Fig. S1 | `src/run_metric_robustness.py`; `figures/make_supp_metric_fig.py` | `results/metric_robustness/table2_metric_robustness.csv`, `metric_branch_assignment.json`; `FigureS1_*` |
| Fig. 3, Tables S9 and S15 | `run_p4.py` (section 6) | `residual_gene_analysis.csv` (per-split, primary), `residual_gene_analysis_ensemble.csv` (secondary), `residual_gene_analysis_by_split.csv`, `residual_matched_total.csv`; `Figure3_*` |
| Fig. 4 | `run_p4.py`; `make_paper_figures.py` | `residual_quintiles.csv`; `Figure4_*` |
| Fig. 5 | p3b, p5, p3a, p3a_breadth; `make_paper_figures.py` | `experiments/{p3b,p5,p3a,p3a_breadth}/outputs/*`; `Figure5_*` |
| Table 4; Tables S1, S2, S7, S8a-b, S17 | `analysis/sufficiency/matched.py` (five fold assignments, averaged) | `results/sufficiency/table_S1, S2, S7, S8a_seed_runs, S8b_seed_summary`, `matched_per_unit_mean.csv`, `matched_per_unit_by_seed.csv` |
| Table S14 | `analysis/sufficiency/c1_modelonly.py` | `results/sufficiency/table_S14_c1_model_only.csv` |
| Table S13 | `analysis/sufficiency/scale_restricted.py` | `results/sufficiency/table_S13_scale_restricted.csv` |
| Table 5 (split-matched row), Table S12 | `analysis/sufficiency/equalinfo.py` | `results/sufficiency/table_S12_equal_information.csv`, `equalinfo_*.csv` |
| Table 5 (gene-disjoint row), Table S10 | `analysis/sufficiency/genecontrol.py` | `results/sufficiency/table_S10_gene_disjoint.csv`, `gene_disjoint_*.csv` |
| Tables S3, S4, S6 | `analysis/sufficiency/consolidate.py` | `results/sufficiency/table_S3, S4, S6` |
| Tables S5 and S16 | `analysis/sufficiency/attacks.py` (fold assignment 0) | `results/sufficiency/table_S5_robustness.csv` |
| Table S8c | `analysis/sufficiency/sensitivity.py` | `results/sufficiency/table_S8c_gene_jackknife.csv` |
| Fig. 6 | `figures/make_figure6.py` | `results/figures/Figure6_*` |

## Seeds and settings

Fold assignments and subsampling: seeds 0-4, errors averaged over the five fits per split-perturbation
slot (primary); robustness variants use fold assignment 0. Gradient boosting: seed 0. Bootstrap: seed 0,
2000 resamples over the 122 perturbations. Grouped sign-flip permutations: 2000, seed 0 (Section 3.9);
5000 for the residual-total correlation (p4, RNG seed 20260906). Gene split for the shuffled-target
control: seed 1. Gene-disjoint control: subsampling seed 0.
Corrector: `HistGradientBoostingRegressor(max_depth=6, max_iter=300, learning_rate=0.06,
min_samples_leaf=50, l2_regularization=1.0)`, <= 250 000 gene-level rows per fold, 10 folds grouped by
perturbation identity.

## Software

Python 3.13.9, numpy 2.4.2, pandas 3.0.0, scipy 1.17.0, scikit-learn 1.8.0, matplotlib 3.10.8,
pyarrow 21.0.0, openpyxl 3.1.5 (exact pins in `requirements.txt`); R 4.4.3 with locfdr 1.1.8 for the
reference classifier only. CPU only. See `SYSTEM.md`.

## Changes in v1.2.0 (2026-12-01)

* C1 versus C3 is now an exactly matched comparison: same folds, target, unit order and subsampled
  training rows; C1's design matrix is C3's plus the model's columns (asserted in `matched.py`). C1 is
  fitted for six distinct models (UCE omitted as a near-duplicate of scBERT).
* All fold-dependent diagnostics are averaged over five fold assignments; seed 0 alone was the most
  favourable seed for the paper's claim. Per-seed results are in Table S8a/b.
* The ten-group leave-perturbed-gene-out control was removed: it held a double out with the genes of
  one group only, so training doubles could still share the partner gene. It is replaced by an exact
  gene-disjoint control (`genecontrol.py`, Table S10).
* Split-matched control (`equalinfo.py`, Table S12; matched scale correction in `scale_restricted.py`, Table S13): C3 and C1 fitted, per split, only on the doubles that
  split's models could train on; model-free nulls and C1-versus-shrinkage contrasts under the same scheme
  (`genecontrol_checks.py` adds the same contrasts for the gene-disjoint control).
* Figure 5 uses tie-broken interaction metrics and states the synergy prevalence; Figure 6 shows the
  unique contribution of six models with gene-disjoint estimates.

## Changes in v1.1.0 (2026-09-27)

* Gene-level stratification now uses the per-split error convention used everywhere else; the earlier
  split-averaged-prediction (ensemble) version is kept as a labelled secondary output.
* Section 3.9 pipeline added (`analysis/sufficiency/`), including a model-free null for scale
  corrections, scale-correction geometry, paired contrasts, a leave-perturbed-gene-out control,
  fold/seed sensitivity and a gene jackknife.
* The transductive per-gene-mean diagnostic now excludes all split copies of the evaluated
  perturbation (the earlier 310-unit version included copies of its own residual).
* rho(residual fraction, total magnitude) and its null are computed on the 122 perturbations.
* Paths made relative to the repository root; `experiments/p4` renamed `experiments/p4_conditional`;
  derived tables moved to the paths the scripts read; the orphan identity-check input is now generated.
* Figures regenerated at 600 dpi with vector PDFs; labels, overlaps and split terminology fixed.

## Licence and citation

Code: MIT (`LICENSE`). Please cite the article and the archived release (`CITATION.cff`).

---

*Part of [syllabus.exe](https://github.com/PManiAwasthi): I take AI apart to see how it really works.*
