# An evaluation decomposition for deep single-cell perturbation-response models

Analysis code and derived results for the study *"What does it mean to outperform an additive
baseline? An evaluation decomposition for deep single-cell perturbation-response models."*

All analyses operate on **publicly deposited, archived prediction artifacts**. No models are trained
and no new experimental data are generated.

---

## What this study does

For a double perturbation, the additive expectation built from the observed single-perturbation
responses,

```
Y_add = Y_A + Y_B - Y_ctrl
```

defines a natural baseline. Its mean squared error is exactly the mean squared non-additive
residual,

```
R = Y_AB - Y_add        MSE_additive = mean(R^2)
T = Y_AB - Y_ctrl       MSE_no-change = mean(T^2)
```

both verified numerically here. "Outperforming the additive baseline" therefore conflates four
distinct estimands, which this code evaluates separately:

| | Estimand | Question | Metrics |
|---|---|---|---|
| **E1** | Overall prediction error | How close is the predicted profile to the observed one? | MSE, MAE |
| **E2** | Control-relative response | Does the model predict the change from control? | Pearson(Δctrl), R²(Δctrl) |
| **E3** | Additive-residual error | Does the model reduce the error remaining after additive composition? | R²(Δadd) |
| **E4** | Residual-space shape | Does the predicted deviation from `Y_add` match the shape of `R`? | Pearson(Δadd) |

Seven deep models and two baselines are evaluated on 122 held-out double perturbations across five
splits, with the **perturbation as the statistical unit** throughout.

---

## Repository layout

```
paper1-perturbation-benchmark/
├── README.md                  this file
├── LICENSE                    MIT
├── CITATION.cff               citation metadata
├── environment.yml            conda environment (Python analysis)
├── environment_R.yml          conda environment (R reference implementation only)
├── requirements.txt           pinned Python versions
├── SYSTEM.md                  OS / hardware / interpreter versions as executed
│
├── src/
│   └── run_metric_robustness.py    metric robustness across E1–E4
│
├── experiments/
│   ├── stage1/                benchmark reproduction; R reference implementation
│   ├── p3b/                   interaction / synergy detection
│   ├── p5/                    prediction reliability
│   ├── p3a/                   perturbation efficiency (+ Replogle proxy check)
│   ├── p3a_breadth/           response breadth (confirmatory)
│   └── p4/                    residual / non-additivity decomposition
│
├── figures/                   figure-generation scripts and rendered figures
├── tables/
│   ├── make_table2_and_supp.py
│   └── derived/               all derived summary tables (64 CSVs)
├── configs/                   run configurations, seeds, pre-registration
├── provenance/                dataset manifests, checksums, verified reference metadata
├── audits/                    automated consistency audit and reference verification
├── scripts/                   per-experiment figure scripts
└── data/                      instructions for obtaining the primary archives
```

---

## Quick start

```bash
# 1. Environment
conda env create -f environment.yml
conda activate paper1-perturbation-eval

# R is needed ONLY to reproduce the reference interaction classifier
conda env create -f environment_R.yml

# 2. Obtain the benchmark archive (not redistributed here; permanently deposited)
#    Zenodo record 16092690
#      double_perturbation_results_predictions.RDS
#      double_perturbation_results_parameters.RDS

# 3. Verify checksums BEFORE analysis
md5sum double_perturbation_results_predictions.RDS
# expected: 8d37871d0a442f721e2c3c7d22efffbe
md5sum double_perturbation_results_parameters.RDS
# expected: 16a800b188229f8457571a416c35921c

# 4. Reference audit (R) — must reproduce 5,035 interactions / 124,000 observations
Rscript experiments/stage1/reproduce_locfdr.R <path-to>/suppl-qqplot.xlsx experiments/stage1/output

# 5. Convert the archive to the neutral analysis format
Rscript experiments/stage1/convert_predictions.R

# 6. Main analyses
python experiments/p3b/run_p3b.py
python experiments/p3b/run_p3b_controls.py
python experiments/p5/run_p5.py
python experiments/p3a/run_p3a.py
python experiments/p3a/inspect_replogle.py     # optional; needs Dataverse datafile 7458695
python experiments/p3a_breadth/run_breadth.py
python experiments/p4/run_p4.py
python src/run_metric_robustness.py

# 7. Figures and tables
python figures/make_paper_figures.py
python figures/make_figure1_v2.py
python figures/make_supp_metric_fig.py
python tables/make_table2_and_supp.py

# 8. Consistency audit — must report 306/306 PASS
python audits/audit_numbers.py
```

---

## Analysis sequence

| Order | Stage | Produces |
|---|---|---|
| 1 | **stage1** — benchmark reproduction | 5,035 interactions / 124,000 observations; local-FDR thresholds (upper 0.2017037, lower −0.2138857); Python classifier matches the R reference on 0 mismatches |
| 2 | **p3b** — interaction detection | Synergy ROC/PR, enrichment, effect-size and within-gene permutation controls |
| 3 | **p5** — prediction reliability | accuracy vs interaction-detection dissociation |
| 4 | **p3a** — perturbation efficiency | efficiency stratification, response-magnitude control, Replogle proxy check |
| 5 | **p3a_breadth** — response breadth | confirmatory test with pre-registered endpoints |
| 6 | **p4** — residual decomposition | identities, residual characterisation, crossing test, gene-level analysis |
| 7 | **src/run_metric_robustness.py** | E1–E4 across six metrics; pre-registered before execution |

Stages 2–7 depend only on the converted archive from stage 1.

---

## Expected outputs

**Main figures**

| File | Content |
|---|---|
| `Figure1_framework_decomposition.png` | Evaluation framework, decomposition, E1–E4; panel f shows the E4-vs-E3 dissociation |
| `Figure2_model_vs_additive.png` | Overall model performance against the additive baseline |
| `Figure3_residual_regimes.png` | Performance across residual-magnitude regimes; the crossing test |
| `Figure4_geneformer_exception.png` | Geneformer's high-\|R\| exception and its weighting dependence |
| `Figure5_candidate_explanations.png` | Interaction detection, reliability, efficiency, breadth |
| `FigureS_metric_robustness.png` | Supplementary: metric robustness across E1–E4 |

**Tables:** `tables/derived/` contains all 64 derived summary tables underlying every figure and
table, so figures can be regenerated **without** re-downloading the primary archive.

---

## Reproducibility notes

- **Perturbation is the statistical unit** throughout. Genes are never treated as independent
  replicates. The single exception — interaction metrics resampled at perturbation-within-split
  (310 units) — is stated wherever those numbers appear.
- **Seeds are fixed.** RNG seed 20260906 for the residual decomposition and the metric-robustness
  analysis; per-experiment seeds are recorded in `configs/`.
- **Random tie-breaking is mandatory** for rank-based interaction metrics: the additive baseline
  produces a constant score by construction, and stable sorting yields a spurious enrichment.
- **Pre-registration.** `configs/phaseB_preregistration.md` was written before the metric-robustness
  analysis was executed.
- **The R implementation is a reference only.** The production evaluation is pure Python and does not
  depend on R; R is required solely to reproduce the archived interaction classifier
  (locfdr 1.1.8, `nulltype = 1`, seed 1).
- **No model was trained.** Repository commit hashes for the external model source code are
  unavailable — those sources were obtained as release archives without version-control metadata.
  The analysis uses the archived prediction artifacts, which is what the deposited record provides.
- **Declared degeneracies.** The no-change baseline has an identically zero control-referenced delta,
  so its Pearson(Δctrl) is undefined; the additive baseline has an identically zero
  additive-referenced delta, so its R²(Δadd) is 0 by construction and its Pearson(Δadd) is
  uninterpretable. These are reported, not concealed, and the no-change baseline is used as the
  reference for E4.

---

## Data

Primary archives are **referenced, not redistributed**. See `data/README.md` for identifiers and
checksums.

## Reference verification

`provenance/reference_final_metadata.json` holds Crossref publisher-deposited metadata for every
reference in the manuscript, retrieved by `audits/verify_references.py`. No bibliographic field was
inferred.

## License

MIT — see `LICENSE`.
