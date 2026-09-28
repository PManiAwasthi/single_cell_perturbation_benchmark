"""Stage 2.16 test suite.

Covers: data schema, metrics, interaction classifier (vs R reference), leakage,
controls, reproducibility.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evaluation" / "src"))

from perturb_eval.predictions.schema import PredictionSet, SchemaError, make_prediction_set
from perturb_eval.splits.taxonomy import SplitSpec, SplitType, assert_same_split
from perturb_eval.metrics import core, interaction, distributional, synergy
from perturb_eval.metrics.interaction import (AHLMANN_ELTZE_REFERENCE, Thresholds,
                                              classify_interactions, count_interactions)
from perturb_eval.baselines import simple as bl
from perturb_eval.statistics.bootstrap import bootstrap_ci
from perturb_eval.controls import controls as ctl
from perturb_eval.validation import leakage

R_REF = ROOT / "stage1" / "r_reference" / "output" / "per_row_reference.csv"


# --------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(0)
    genes = [f"G{i}" for i in range(30)]
    perts = [f"P{i}+P{j}" for i in range(5) for j in range(5, 8)]
    rows = []
    for p in perts:
        base = rng.normal(0, 1, len(genes))
        for g, ctrl in zip(genes, base):
            a = ctrl + rng.normal(0.3, 0.1)
            b = ctrl + rng.normal(0.2, 0.1)
            ab = a + b - ctrl + rng.normal(0, 0.05)
            rows.append(dict(perturbation=p, gene=g, ctrl=ctrl, A=a, B=b, AB=ab))
    df = pd.DataFrame(rows)
    df["error"] = df.AB - (df.A + df.B - df.ctrl)
    df["observation"] = df.AB
    df["obs_delta"] = df.AB - df.ctrl
    df["prediction"] = df.AB + np.random.default_rng(1).normal(0, 0.05, len(df))
    df["pred_delta"] = df.prediction - df.ctrl
    df["control"] = df.ctrl
    return df


# ============================================================== DATA / SCHEMA
def test_schema_requires_columns():
    with pytest.raises(SchemaError):
        PredictionSet(pd.DataFrame({"dataset": ["d"]}))


def test_schema_rejects_positional_gene_ids(toy):
    t = toy.assign(dataset="d", model="m", split="s", cell_context="c")[
        ["dataset", "model", "split", "cell_context", "perturbation", "gene",
         "prediction", "observation"]]
    with pytest.raises(SchemaError, match="position"):
        PredictionSet(t, gene_id_kind="position")


def test_schema_rejects_duplicates(toy):
    t = toy.assign(dataset="d", model="m", split="s", cell_context="c")
    t = pd.concat([t, t.head(1)])
    with pytest.raises(SchemaError, match="duplicated"):
        make_prediction_set(t, dataset="d", model="m", split="s")


def test_delta_requires_control(toy):
    t = toy.drop(columns=["control"]).assign(dataset="d", model="m", split="s", cell_context="c")
    ps = make_prediction_set(t, dataset="d", model="m", split="s")
    with pytest.raises(SchemaError, match="control"):
        ps.delta()


# ================================================================== METRICS
def test_pointwise_known_values():
    assert core.mse([1, 2, 3], [1, 2, 3]) == 0.0
    assert core.mae([0, 0], [1, 3]) == 2.0
    assert core.pearson_delta([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)


def test_constant_vector_is_not_estimable():
    """A constant vector has undefined correlation -- must not silently be 0."""
    assert np.isnan(core.pearson_delta([1, 1, 1, 1], [1, 2, 3, 4]))


def test_missing_genes_excluded_and_counted(toy):
    d = toy.copy()
    d.loc[d.gene == "G0", "obs_delta"] = d.loc[d.gene == "G0", "obs_delta"].iloc[0]
    r = core.macro_per_gene(d)
    assert r["n_genes_excluded"]["no_variance"] >= 1


def test_aggregate_and_macro_both_reported(toy):
    r = core.aggregate_and_macro(toy)
    assert "aggregate_pearson_delta" in r and "macro_per_gene_pearson_delta" in r


def test_macro_per_gene_penalises_perturbation_blind_predictor(toy):
    """The core diagnostic: a per-gene constant prediction must score ~0 macro."""
    blind = toy.copy()
    blind["pred_delta"] = blind.groupby("gene")["obs_delta"].transform("mean")
    r = core.macro_per_gene(blind)
    assert abs(r["macro"]) < 0.15 or np.isnan(r["macro"])


def test_effect_size_deciles(toy):
    d = core.add_effect_size_decile(toy)
    assert d["effect_size_decile"].nunique() > 1
    assert d.attrs["effect_size_measure"] == "l2"


def test_target_gene_masking_removes_rows():
    df = pd.DataFrame({"perturbation": ["A+B", "A+B"], "gene": ["A", "X"],
                       "obs_delta": [1.0, 2.0], "pred_delta": [1.0, 2.0]})
    out = core.mask_target_genes(df)
    assert len(out) == 1 and out.iloc[0]["gene"] == "X"
    assert out.attrs["n_target_rows_removed"] == 1


# ======================================================== INTERACTION vs R
@pytest.mark.skipif(not R_REF.exists(), reason="R reference output not present")
def test_python_classifier_matches_r_reference_exactly():
    """Stage 2.5: the R implementation is authoritative; Python must agree."""
    ref = pd.read_csv(R_REF)
    py = classify_interactions(ref[["AB", "A", "B", "ctrl", "error"]], AHLMANN_ELTZE_REFERENCE)
    assert (py["pert_same_dir"].to_numpy() == ref["pert_same_dir"].to_numpy()).all()
    assert (py["label"].astype(str).to_numpy() == ref["label"].astype(str).to_numpy()).all()


@pytest.mark.skipif(not R_REF.exists(), reason="R reference output not present")
def test_interaction_count_matches_published_5035():
    ref = pd.read_csv(R_REF)
    c = count_interactions(ref, AHLMANN_ELTZE_REFERENCE)
    assert c["n_interactions"] == 5035
    assert c["n_total"] == 124000


@pytest.mark.skipif(not R_REF.exists(), reason="R reference output not present")
def test_published_class_proportions():
    ref = pd.read_csv(R_REF)
    n = len(ref)
    vc = ref["label"].value_counts()
    assert vc.get("Buffering", 0) / n == pytest.approx(0.023, abs=1e-3)   # 2.3%
    assert vc.get("Synergy", 0) / n == pytest.approx(0.006, abs=1e-3)     # 0.6%
    assert vc.get("Cryptic", 0) == 0                                       # 0%


def test_taxonomy_has_no_opposite_class():
    assert "Opposite" not in interaction.CLASSES
    assert set(interaction.CLASSES) == {"Additive", "Other", "Buffering", "Synergy", "Cryptic"}


def test_reachable_classes():
    """Synergy, Buffering, Other, Additive are reachable. Cryptic is NOT --
    see test_cryptic_is_structurally_unreachable."""
    th = Thresholds(upper=0.2, lower=-0.2)
    rows = [
        dict(ctrl=0.0, A=1.0, B=1.0, AB=2.5),    # same dir, ctrl<add, err=+0.5 -> Synergy
        dict(ctrl=0.0, A=1.0, B=1.0, AB=1.5),    # same dir, ctrl<add, err=-0.5 -> Buffering
        dict(ctrl=0.0, A=1.0, B=-1.0, AB=0.5),   # opposite dirs, |err|>thr  -> Other
        dict(ctrl=0.0, A=1.0, B=1.0, AB=2.0),    # err=0                     -> Additive
    ]
    df = pd.DataFrame(rows)
    df["error"] = df.AB - (df.A + df.B - df.ctrl)
    lab = classify_interactions(df, th)["label"].astype(str).tolist()
    assert lab == ["Synergy", "Buffering", "Other", "Additive"]


def test_cryptic_is_structurally_unreachable():
    """Documented property of the ARCHIVED classifier, not of our port.

    Cryptic branch 3 needs  pert_same_dir AND ctrl < add AND AB < ctrl.
    pert_same_dir requires sign(AB-ctrl) == sign(A-ctrl); with ctrl < add and
    both singles up, sign(A-ctrl)=+1, so AB > ctrl -- contradicting AB < ctrl.
    Branch 4 is the mirror image. Hence Cryptic can never fire.

    Consequence: the published "0% opposite direction" is a STRUCTURAL
    consequence of the branch conditions, not an empirical statement about the
    data. This must not be read as evidence that cryptic interactions are absent.
    """
    rng = np.random.default_rng(0)
    n = 20000
    A = rng.normal(0, 1, n); B = rng.normal(0, 1, n); C = rng.normal(0, 1, n)
    AB = rng.normal(0, 2, n)
    add = A + B - C
    same = (np.sign(A - C) == np.sign(B - C)) & (np.sign(AB - C) == np.sign(A - C))
    b3 = same & (C < add) & (AB < C)
    b4 = same & (C > add) & (AB > C)
    assert b3.sum() == 0 and b4.sum() == 0

    df = pd.DataFrame(dict(ctrl=C, A=A, B=B, AB=AB))
    df["error"] = df.AB - add
    lab = classify_interactions(df, Thresholds(upper=0.2, lower=-0.2))
    assert (lab["label"].astype(str) == "Cryptic").sum() == 0


def test_pert_same_dir_guard():
    th = Thresholds(upper=0.2, lower=-0.2)
    df = pd.DataFrame([dict(ctrl=0.0, A=1.0, B=-1.0, AB=0.6)])
    df["error"] = df.AB - (df.A + df.B - df.ctrl)
    out = classify_interactions(df, th)
    assert not out["pert_same_dir"].iloc[0]
    assert out["label"].iloc[0] == "Other"   # never Synergy without the guard


def test_threshold_validation():
    with pytest.raises(ValueError):
        Thresholds(upper=-0.1, lower=-0.2)


# ================================================================ BASELINES
def test_baselines_execute(toy):
    genes = toy.gene.unique()
    control = toy.groupby("gene")["ctrl"].first()
    train = toy[toy.perturbation.isin(toy.perturbation.unique()[:8])]
    test_p = toy.perturbation.unique()[8:]
    assert len(bl.no_change(test_p, genes, control)) == len(test_p) * len(genes)
    assert len(bl.train_mean(train, test_p, genes)) == len(test_p) * len(genes)
    mr = bl.marginal_response(train, test_p, genes, control=control)
    assert "pred_delta" in mr and mr["pred_delta"].notna().all()


def test_additive_baseline_is_exact_when_data_is_additive():
    genes = ["g1", "g2"]
    singles = pd.DataFrame({"perturbation": ["A", "A", "B", "B"],
                            "gene": genes * 2, "observation": [2.0, 3.0, 4.0, 5.0]})
    control = pd.Series({"g1": 1.0, "g2": 1.0})
    out = bl.additive(singles, ["A+B"], control)
    assert out["prediction"].tolist() == [5.0, 7.0]   # 2+4-1, 3+5-1


def test_additive_skips_unavailable_singles():
    singles = pd.DataFrame({"perturbation": ["A"], "gene": ["g1"], "observation": [2.0]})
    out = bl.additive(singles, ["A+B"], pd.Series({"g1": 1.0}))
    assert len(out) == 0     # unavailable, not imputed


# ============================================================ DISTRIBUTIONAL
def test_not_estimable_on_small_samples():
    X = np.random.default_rng(0).normal(size=(5, 4))
    r = distributional.mmd2_rbf(X, X)
    assert r["estimable"] is False and np.isnan(r["value"])


def test_mmd2_near_zero_for_same_distribution():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5)); Y = rng.normal(size=(200, 5))
    r = distributional.mmd2_rbf(X, Y)
    assert r["estimable"] and abs(r["value"]) < 0.05


def test_mmd2_detects_shift():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5)); Y = rng.normal(size=(200, 5)) + 3.0
    assert distributional.mmd2_rbf(X, Y)["value"] > distributional.mmd2_rbf(X, X + 0.01)["value"]


def test_wasserstein_disabled_by_default():
    X = np.random.default_rng(0).normal(size=(100, 3))
    r = distributional.wasserstein_1d(X, X)
    assert r["estimable"] is False and "disabled by policy" in r["reason"]


def test_energy_and_local_e_run():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 4)); Y = rng.normal(size=(120, 4)) + 1.0
    assert distributional.energy_distance(X, Y)["value"] > 0
    assert distributional.local_e_distance(X, Y)["estimable"]


# ================================================================= LEAKAGE
def test_perturbation_leakage_detected(toy):
    tr = toy[toy.perturbation.isin(toy.perturbation.unique()[:8])]
    with pytest.raises(AssertionError):
        leakage.run_all_leakage_checks(tr, tr, strict=True)


def test_clean_split_passes(toy):
    ps = toy.perturbation.unique()
    tr = toy[toy.perturbation.isin(ps[:8])]
    te = toy[toy.perturbation.isin(ps[8:])]
    out = leakage.run_all_leakage_checks(tr, te, strict=True)
    assert out[out.check == "perturbation_leakage"]["passed"].item()


def test_split_integrity_flags_mismatch(toy):
    spec = SplitSpec(kind=SplitType.UNSEEN_COMBINATION, name="x", source="test")
    r = leakage.check_split_integrity(spec, toy, toy)
    assert not r["passed"]


def test_assert_same_split_refuses_mismatch():
    a = SplitSpec(kind=SplitType.IID, name="a", source="t")
    b = SplitSpec(kind=SplitType.IID, name="b", source="t")
    with pytest.raises(ValueError, match="refusing to compare"):
        assert_same_split(a, b)


# ================================================================ CONTROLS
def test_shuffled_labels_destroy_macro_signal(toy):
    def m(d):
        return core.macro_per_gene(d)["macro"]
    r = ctl.shuffled_label_check(toy, m, n_repeats=5)
    assert r["passed"], r["verdict"]


def test_planted_synergy_is_recovered(toy):
    th = Thresholds(upper=0.2, lower=-0.2)
    r = ctl.planted_signal_check(toy, th, prevalence=0.1, magnitude=1.0)
    assert r["passed"], r["verdict"]


def test_planted_control_marks_rows(toy):
    p = ctl.plant_synergy(toy, prevalence=0.1, magnitude=1.0)
    assert p["planted"].sum() > 0
    assert np.allclose(p["error"], p["AB"] - (p["A"] + p["B"] - p["ctrl"]))


# =============================================================== STATISTICS
def test_bootstrap_requires_valid_unit(toy):
    with pytest.raises(ValueError):
        bootstrap_ci(toy, lambda d: 0.0, unit="not_a_unit")


def test_bootstrap_reports_resampling_unit(toy):
    r = bootstrap_ci(toy, lambda d: float(d["obs_delta"].mean()),
                     unit="perturbation", n_boot=50, seed=0)
    assert r["resampling_unit"] == "perturbation"
    assert r["ci_low"] <= r["point"] <= r["ci_high"]


def test_bootstrap_warns_on_cell_unit(toy):
    d = toy.assign(cell=np.arange(len(toy)))
    r = bootstrap_ci(d, lambda x: float(x["obs_delta"].mean()), unit="cell",
                     n_boot=20, seed=0)
    assert r["warning"] is not None


# =========================================================== REPRODUCIBILITY
def test_same_seed_same_result(toy):
    f = lambda: bootstrap_ci(toy, lambda d: float(d["obs_delta"].mean()),
                             unit="perturbation", n_boot=50, seed=7)
    assert f() == f()


def test_shuffle_is_deterministic_given_seed(toy):
    a = ctl.shuffle_perturbation_labels(toy, seed=3)["perturbation"].tolist()
    b = ctl.shuffle_perturbation_labels(toy, seed=3)["perturbation"].tolist()
    assert a == b


# ================================================================= SYNERGY
def test_tpr_fdp_curve_monotone_and_bounded(toy):
    rng = np.random.default_rng(0)
    truth = rng.random(len(toy)) < 0.05
    score = rng.random(len(toy)) + truth * 0.5
    c = synergy.tpr_fdp_curve(truth, score)
    assert c["tpr"].between(0, 1).all() and c["fdp"].between(0, 1).all()
    assert c["tpr"].is_monotonic_increasing


def test_synergy_analysis_runs(toy):
    d = toy.assign(pred_AB=toy["AB"])
    r = synergy.synergy_analysis(d, Thresholds(upper=0.2, lower=-0.2))
    assert "Synergy" in r["classes"] and "Buffering" in r["classes"]
