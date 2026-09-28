# perturb-eval — Stage 2 evaluation harness

Research **infrastructure**, not a paper. It evaluates perturbation-prediction
artifacts consistently across datasets, splits and models.

**Central principle: prediction generation is separate from prediction evaluation.**
Models emit standardized artifacts; this library scores them.

```
STAGE 1 (Ahlmann-Eltze reference)  ->  STAGE 2 (this harness)  ->  P3-B / P1*
        PASS                              PASS                     not started
```

## Install

```bash
pip install -e evaluation           # numpy, pandas, scipy
pip install -e "evaluation[io,test]"
pytest evaluation/tests -q          # 41 tests
```

R is **not** a dependency. It is confined to `stage1/r_reference/`, where it
serves only as the authoritative reference for the archived `locfdr` procedure.

## Layout

```
src/perturb_eval/
  predictions/schema.py   standard format; refuses positional gene IDs
  splits/taxonomy.py      SplitType, SplitSpec, assert_same_split
  baselines/simple.py     no_change, train_mean, marginal_response, additive, linear_model
  metrics/core.py         pointwise, macro-per-gene, effect-size strata, target masking
  metrics/interaction.py  archived Ahlmann-Eltze classifier (validated vs R)
  metrics/synergy.py      per-class TPR/FDP, matched-FDP comparison
  metrics/distributional.py  MMD2, E-distance, local E-distance, Frechet
  statistics/bootstrap.py CIs with an explicit resampling unit
  controls/controls.py    shuffled-prediction negative + planted-synergy positive
  validation/leakage.py   automated leakage assertions
  reporting/run.py        results.json / results.csv / report.md with provenance
```

## Design decisions that are deliberate

**Aggregate and macro-per-gene are always reported together.** `aggregate_and_macro()`
returns both. The dissociation between them is the scientific object of interest;
neither substitutes for the other.

**Positional gene IDs are rejected at the schema boundary.** `gene_id_kind="position"`
raises. This is the scDFM failure mode found in Stage 1: its shipped predictions
carry `var/_index` of `"0".."999"`, which cannot be aligned to any other gene
space. Refusing them prevents a silent, unfounded comparison.

**Splits are first-class.** `assert_same_split` refuses to compare results computed
under different splits. The Ahlmann-Eltze, scDFM and scPerturBench splits are
declared separately and never merged.

**Wasserstein is disabled by default.** Documented high-dimensional failure modes
(it can *decrease* as a predicted distribution becomes more concentrated). Pass
`allow=True` to override; it warns and is flagged `primary=False`.

**NOT_ESTIMABLE instead of a misleading number.** Distributional metrics return
an explicit non-estimable record when cells per condition fall below threshold
(MMD2/E-distance 25, Frechet 50).

**Constant vectors give NaN, not 0.** An undefined correlation is reported as
undefined.

**The bootstrap resampling unit is mandatory** and echoed in every result, with
a warning when the unit is `cell` (pseudoreplication risk).

**Baselines are not optional.** `no_change`, `train_mean`, `marginal_response`,
`additive`, `linear_model`. The `marginal_response` baseline is the regression
analogue of CORE's gene-prior voting: perturbation-blind by construction, and
therefore uninformative under macro-per-gene scoring. Any model that fails to
beat it per-gene is not using perturbation identity.

## Validation status

| Check | Result |
|---|---|
| Python interaction classifier vs R `locfdr` 1.1-8 | **0 / 124,000 mismatches** (labels and `pert_same_dir`) |
| Interaction count | **5,035 / 124,000** — matches the published figure exactly |
| Class proportions | Buffering 2.32%, Synergy 0.61%, Cryptic 0% — match the published 2.3% / 0.6% / 0% |
| Shuffled-prediction negative control | metric collapses (PASS) |
| Planted-synergy positive control | recall 1.00 (PASS) |
| Test suite | **41 passed** |

### Two findings recorded during validation

1. **The `Cryptic` class is structurally unreachable.** Its two branches require
   `pert_same_dir` together with `AB < ctrl` (resp. `AB > ctrl`), which the guard
   makes contradictory. Verified analytically and on 20,000 random rows, and it
   explains `Cryptic = 0` in the archived data. **The published "0% opposite
   direction" is therefore a property of the classifier's branch conditions, not
   an empirical statement about biology.** Do not cite it as evidence that such
   interactions are absent.

2. **Shuffling the `perturbation` label column is a no-op** for any metric that
   pairs prediction with observation row-wise. The correct negative control
   permutes *predictions* across perturbations within each gene
   (`shuffle_predictions_within_gene`). The original label-shuffle is retained
   for distribution-level use but is not what `shuffled_label_check` calls.

## Quick use

```python
from perturb_eval.metrics.interaction import AHLMANN_ELTZE_REFERENCE, classify_interactions
from perturb_eval.metrics import core, synergy
from perturb_eval.controls import controls as ctl

labelled = classify_interactions(df, AHLMANN_ELTZE_REFERENCE)
scores   = core.aggregate_and_macro(df)            # both metrics, always
result   = synergy.synergy_analysis(df.assign(pred_AB=preds), AHLMANN_ELTZE_REFERENCE)
control  = ctl.shuffled_label_check(df, lambda d: core.macro_per_gene(d)["macro"])
```

A worked end-to-end run is in `outputs/stage2_smoke/` (`report.md`, `results.json`).

## Not implemented on purpose

- No locfdr port. Threshold estimation stays in R; this library consumes
  thresholds. Only the deterministic classification is ported, and it is
  validated row-by-row.
- No dataset-specific loaders yet — Stage 1 left the Norman gene identity
  unresolved (`stage1/norman/split_reconciliation.md`), so no loader could be
  written without guessing a mapping.
