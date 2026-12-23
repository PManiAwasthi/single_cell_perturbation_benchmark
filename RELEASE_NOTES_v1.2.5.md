Code, frozen derived tables and the script-to-output map for the manuscript
"Deep-model predictions do not improve on model-free corrections of the additive
expectation on a CRISPRa double-perturbation benchmark".

This release contains every analysis reported in the manuscript. It supersedes
v1.2.0; the v1.2.1 to v1.2.4 tags were never published as releases, so
their contents are included here.

## Added since v1.2.0

**Descriptive biology of the non-additive residual (Section 3.3)** —
`analysis/biology/residual_biology.py`. Characterises the residual from observed
data only, with no model predictions:

- per-double least-squares slope of the observed total response on the additive
  effect through the origin: median 0.83, below one for 73% of doubles, so the
  measured double response falls short of additive composition;
- 22% of the residual sum of squares sits in the top 5% of readout genes, led by
  haemoglobin and glycophorin genes;
- 32% sits in the top 10% of doubles, four of the five largest involving a
  C/EBP-family factor.

Intervals are percentile bootstrap over the 122 doubles (2000 resamples for the
slope, 500 for the gene share). These quantities are descriptive; no inferential
claim depends on them.

**C1 without cross-model consensus summaries (Table S14)** —
`analysis/sufficiency/c1_modelonly.py`. Sensitivity analysis removing the three
features that compare a model with the other models' consensus.

**Matched scale correction under restricted calibration (Table S13)** —
`analysis/sufficiency/scale_restricted.py`. Each model with adaptive alpha against
the additive effect with adaptive alpha, under split-matched and gene-disjoint
calibration, with Benjamini-Hochberg correction.

**Conference Figure 3** — `figures/make_conf_regimes.py`, the matched comparison
across the three calibration regimes.

## Changed

- `scripts/run_all.sh` now runs the residual-biology analysis after the
  archive-dependent experiments.
- README: script-to-output map updated for the current manuscript table numbers
  (main Tables 1-5, Supplementary Tables S1-S17) and the new analysis.
- Version bumped to 1.2.2 in `CITATION.cff`.

**Robustness checks (`analysis/robustness/detection_streams_concentration.py`)** —
three additions supporting Supplementary Results S8 and S11, none requiring retraining:

- bootstrap confidence intervals for interaction-detection PR-AUC, resampled over
  the same (seed, perturbation) slot as the existing enrichment intervals, closing
  the one interval-free comparison in the supplement;
- characterisation of the archived prediction streams. Measured within a split, as it
  must be, the scBERT stream is constant across the 62 doubles to float32 precision
  (standard deviation 7e-09), which is why it scores exactly chance on the retrieval
  metrics: a predictor whose output does not depend on the query induces one fixed
  candidate ordering;
  UCE varies by 0.18% of the ground truth's within-gene spread, scGPT 13%, scFoundation
  29%, GEARS 45% and Geneformer 96%;
- residual gene concentration recomputed with haemoglobin and glycophorin genes
  removed, showing the concentration is reduced but not abolished.

**Retrieval metrics (`analysis/robustness/retrieval_metrics.py`)** — normalised inverse
rank (NIR) and the perturbation discrimination score (PDS), the two rank-based metrics in
the Miller et al. (2026) calibration panel that can be computed from pseudobulk profiles
alone. On the archived predictions the additive baseline reaches NIR 0.980 and PDS 0.960,
above every one of the seven archived streams on both metrics, with every interval
excluding zero and no split dissenting. The scBERT stream scores exactly chance, because
within a split it emits the same profile for every double.

**Script-to-output map** — the Table 2 row now records that its confidence-interval
column is read from `results/sufficiency/table_S1_sufficiency.csv`, shared with
Supplementary Table S1, and a row was added for Supplementary Results S11.

## Citation

Archived at Zenodo. Concept DOI (all versions): https://doi.org/10.5281/zenodo.24721958
