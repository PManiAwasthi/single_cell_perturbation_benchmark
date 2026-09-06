# Phase B — Pre-registered Analysis Specification

**Written before any Phase B computation was run.** Data: the existing prediction archive only
(`experiments/p3b/outputs/analysis_table.parquet`). No new predictions, no new models, no new data,
no threshold selection.

---

## 1. Fixed inputs

| Item | Value |
|---|---|
| Predictions | archived, unmodified: 9 streams × 5 seeds × 62 held-out doubles × 1,000 genes |
| Perturbations | 122 unique; seeds averaged within perturbation for pooled tests |
| Statistical unit | **perturbation** |
| Bootstrap | 2,000 percentile resamples of perturbations, RNG seed 20260906 (as P4) |
| Baselines | `additive_model` = Y_A + Y_B − Y_ctrl; `no_change` = Y_ctrl. Reported separately, never combined |
| Primary endpoint | **MSE. Unchanged. Not replaced.** |

## 2. Quantities

Per (method, seed, perturbation), over the 1,000 readout genes, with
`add = Y_A + Y_B − Y_ctrl`, `ctrl = Y_ctrl`, `y = Y_AB`, `p = prediction`:

| # | Metric | Definition | Estimates | Better |
|---|---|---|---|---|
| 1 | MSE | mean (p − y)² | absolute squared error | lower |
| 2 | MAE | mean \|p − y\| | absolute error, outlier-robust | lower |
| 3 | Pearson(Δctrl) | corr(p − ctrl, y − ctrl) | **shape** agreement of the control-referenced response; scale- and shift-invariant | higher |
| 4 | R²(Δctrl) | 1 − Σ(p − y)² / Σ(y − ctrl)² | fraction of control-referenced squared response explained; null = no-change | higher |
| 5 | Pearson(Δadd) | corr(p − add, y − add) | **shape** agreement of the *non-additive residual*: does the model predict the interaction pattern? | higher |
| 6 | R²(Δadd) | 1 − Σ(p − y)² / Σ(y − add)² | fraction of non-additive squared response explained; null = additive | higher |

### 2.1 Two algebraic facts, stated in advance

Both follow from the identities already established in P4 and must be declared so that no
"alternative metric" is presented as more independent than it is:

- `R²(Δctrl) = 1 − MSE_model / MSE_no_change`, because `MSE_no_change ≡ mean((y − ctrl)²)`.
- `R²(Δadd) = 1 − MSE_model / MSE_additive`, because `MSE_additive ≡ mean((y − add)²)`.

**Therefore metrics 4 and 6 are per-perturbation renormalisations of MSE by a baseline error, not
independent estimands.** Within a perturbation they rank methods identically to MSE. They differ
from MSE only in how perturbations are *weighted when aggregated* — normalising each perturbation by
its own baseline error before averaging. This is exactly the question of whether the aggregate
verdict is driven by a few high-magnitude perturbations, and is worth reporting for that reason
alone.

Metrics 3 and 5 (Pearson) are genuinely different: mean-centred, scale-invariant, insensitive to
error magnitude.

### 2.2 Declared structural degeneracies

Recorded now, not discovered later:

- `additive_model` has `p − add ≡ 0`. **Pearson(Δadd) is undefined** and `R²(Δadd) ≡ 0` by
  construction. Reported as degenerate, excluded from Pearson(Δadd) rankings.
- `no_change` has `p − ctrl ≡ 0`. **Pearson(Δctrl) is undefined**; `R²(Δctrl) ≡ 0` by construction.
  Same treatment.
- Any perturbation where a delta vector has zero variance yields undefined Pearson; counted and
  reported, not silently dropped.

### 2.3 Sign convention

**Advantage is always oriented so that positive = model better than the additive baseline.**

- MSE, MAE (lower is better): `advantage = metric_additive − metric_model`
- Pearson, R² (higher is better): `advantage = metric_model − metric_additive`

Stated per column in every output table.

## 3. Tier 3 — |R|-stratified re-presentation

Re-presentation of the existing P4 gene-level analysis (`residual_gene_analysis.csv`). Gene split is
the **already-fixed** rule: within each perturbation, top 20% of genes by |R| versus the remaining
80%. **Not re-derived, not re-tuned.** Presented as the equal-weighted versus |R|-weighted
comparison, which is the direct test of the signal-dilution argument.

## 4. Pre-specified outcome branches

Recorded before results are examined.

| Branch | Condition | Interpretation |
|---|---|---|
| **A — additive robust across metrics** | Additive advantage remains ≥ 0 with CIs excluding zero (or spanning zero) for all deep models on **all six** metrics | The conclusion does not depend on MSE. Central claim strengthened; wording largely unchanged. |
| **B — metric-dependent** | Additive wins on MSE/MAE but one or more deep models beat it on Pearson(Δctrl)/R²(Δctrl) and/or Pearson(Δadd)/R²(Δadd) | The paper **must** distinguish error magnitude from profile-shape agreement. No claim of universal deep-model failure. Requires explicit rewording, not a footnote. |
| **C — deep models clearly better under alternative metrics** | Deep models beat additive on a majority of the six with CIs excluding zero | Current framing is incomplete or misleading. **STOP and report before editing.** |
| **D — uninterpretable** | Degeneracies or structural differences prevent clean comparison | Document the limitation; do not force a conclusion. |

Branch is assigned from the outputs before any manuscript wording is drafted.

## 5. Explicitly excluded

WMSE, DEG-based weighting, DRF, NIR, technical/interpolated duplicate baselines, cell-level
analyses, any new threshold, any change to the held-out split, seed structure or predictions.

## 6. Stop rule

If the result falls in branch **C**, execution halts and is reported before any manuscript edit.
