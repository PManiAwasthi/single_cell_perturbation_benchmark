"""Shared library for the information-sufficiency diagnostics (Section 3.9).

Consolidated from the development code (A1/src/a1.py and A1/experiments/exp3_improve.py);
only the functions used by the paper are kept. Nothing here reads Y_AB or R of a unit outside
its calibration folds.

Paths are relative to the repository root and can be overridden with PERTURB_DATA.
Run every script from the repository root.
"""
import os
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("PERTURB_DATA", ROOT / "data" / "ahlmann_eltze"))
OUT = ROOT / "results" / "sufficiency"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = OUT / "_cache.npz"                      # regenerated, not committed

MODELS = ["scbert", "uce", "scgpt", "gears", "geneformer", "scfoundation", "cpa"]
NGENE = 1000
K, SEED, SUB = 10, 0, 250_000                    # folds, seed, max gene-level rows per fold fit
NBOOT, NPERM = 2000, 2000


# ------------------------------------------------------------------ data
def load():
    """Arrays indexed by unit u = (split, perturbation); 310 units x 1000 genes.

    Y_add, R, ctrl, A, B : (U, G)   model-independent, observed
    P[m]                 : (U, G)   model m's archived prediction for the split in which u was held out
    pert[u], seed[u]                unit identity
    """
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=True)
        d = {k: z[k] for k in z.files}
        d["P"] = d["P"].item()
        return d
    gt = pd.read_csv(DATA / "ground_truth_wide.tsv.gz", sep="\t")
    gt = gt.rename(columns={"pert_group": "pert", "error": "R"})
    gt["Y_add"] = gt.A + gt.B - gt.ctrl
    pr = pd.read_csv(DATA / "model_predictions_heldout.tsv.gz", sep="\t",
                     usecols=["seed", "method", "perturbation", "gene_name", "prediction"])
    pr = pr[pr.method.isin(MODELS)].rename(columns={"perturbation": "pert"})
    pr["seed"] = pr.seed.astype(int)
    units = pr[["seed", "pert"]].drop_duplicates().sort_values(["pert", "seed"]).reset_index(drop=True)
    genes = sorted(gt.gene_name.unique())
    gi = {g: i for i, g in enumerate(genes)}
    ui = {(s, p): i for i, (s, p) in enumerate(zip(units.seed, units.pert))}

    def grid(df, col):
        out = np.full((len(units), NGENE), np.nan, np.float64)
        r = df.set_index(["seed", "pert"]).index.map(ui.get)
        keep = pd.notna(r)
        out[np.array(r[keep], int), df.gene_name.map(gi).values[keep]] = df[col].values[keep]
        return out

    gsub = gt.merge(units, on=["seed", "pert"])
    d = {k: grid(gsub, k) for k in ["Y_add", "R", "ctrl", "A", "B"]}
    d["P"] = {m: grid(pr[pr.method == m], "prediction") for m in MODELS}
    d["pert"], d["seed"], d["genes"] = units.pert.values, units.seed.values, np.array(genes)
    for k in ["Y_add", "R", "ctrl", "A", "B"]:
        assert not np.isnan(d[k]).any(), k
    for m in MODELS:
        assert not np.isnan(d["P"][m]).any(), m
    np.savez_compressed(CACHE, **d)
    return d


# ------------------------------------------------------------ features
def _rms(x):
    return np.sqrt((x ** 2).mean(1))


def _cos(x, y):
    return (x * y).sum(1) / np.maximum(np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1), 1e-12)


def _lg(v):
    return np.log(np.maximum(v, 1e-8))


def model_features(d, m):
    """Fourteen inference-visible perturbation-level summaries of model m's output (+ its deviation).
    Uses model m's prediction, the other models' predictions (cross-MODEL consensus/disagreement)
    and the observed singles/control. Never reads R."""
    Dadd = d["P"][m] - d["Y_add"]
    add_eff = d["Y_add"] - d["ctrl"]
    pred_eff = d["P"][m] - d["ctrl"]
    Aeff, Beff = d["A"] - d["ctrl"], d["B"] - d["ctrl"]
    cons = np.mean([d["P"][o] - d["Y_add"] for o in MODELS if o != m], 0)
    X = np.c_[_lg(_rms(Dadd)), _lg(_rms(add_eff)), _lg(_rms(pred_eff)),
              _lg(_rms(Dadd) / np.maximum(_rms(add_eff), 1e-8)),
              _lg(_rms(Aeff)), _lg(_rms(Beff)), _cos(Aeff, Beff),
              _cos(Dadd, add_eff), _lg(_rms(Dadd - cons)), _cos(Dadd, cons),
              _lg(_rms(pred_eff) / np.maximum(_rms(add_eff), 1e-8)), _cos(pred_eff, add_eff),
              (np.abs(Dadd) > np.abs(add_eff)).mean(1), _lg(_rms(cons))]
    return X, Dadd


def singles_summaries(d):
    """Four perturbation-level summaries computed from the observed singles and control only."""
    Aeff, Beff = d["A"] - d["ctrl"], d["B"] - d["ctrl"]
    add_eff = d["Y_add"] - d["ctrl"]
    return np.c_[_lg(_rms(Aeff)), _lg(_rms(Beff)), _cos(Aeff, Beff), _lg(_rms(add_eff))]


def c3_design(d, with_gene=True):
    """Gene-level design matrix of the singles-only corrector C3 (one row per unit x gene)."""
    n, G = d["R"].shape
    add_eff = d["Y_add"] - d["ctrl"]
    cols = [add_eff.ravel(), d["ctrl"].ravel(), d["A"].ravel(), d["B"].ravel()]
    if with_gene:
        cols.append(np.tile(np.arange(G), n))
    so = singles_summaries(d)
    cols += [np.repeat(so[:, j], G) for j in range(so.shape[1])]
    return np.c_[tuple(cols)]


# -------------------------------------------------------------- alphas
def oracle_alpha(R, D):
    """Per-unit least-squares scale alpha* = <R,D>/<D,D> and its precision weight <D,D>.
    ONLY legitimate for calibration units."""
    num, den = (R * D).sum(1), (D ** 2).sum(1)
    return num / np.maximum(den, 1e-12), den


def folds(pert, k=K, seed=SEED):
    """K folds grouped by perturbation identity: all splits of a perturbation share a fold."""
    u = np.unique(pert)
    rng = np.random.default_rng(seed)
    assign = {p: i for p, i in zip(rng.permutation(u), np.arange(len(u)) % k)}
    return np.array([assign[p] for p in pert])


def global_alpha(a_star, w, fold):
    """One alpha per fold, precision-weighted, fitted on the other folds only."""
    out = np.empty(len(a_star))
    for f in np.unique(fold):
        tr = fold != f
        out[fold == f] = (a_star[tr] * w[tr]).sum() / w[tr].sum()
    return out


def gb_alpha(X, y, w, fold):
    """Adaptive alpha: weighted gradient boosting of alpha* on inference-visible features,
    fitted on the other folds; clipped to [0, 1]."""
    out = np.empty(len(y))
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        g = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05,
                                          min_samples_leaf=20, l2_regularization=1.0,
                                          random_state=SEED)
        g.fit(X[tr], y[tr], sample_weight=w[tr])
        out[te] = g.predict(X[te])
    return np.clip(out, 0, 1)


def subsample_rows(fold, G, rng):
    """Per-fold training-row subsample (gene-level rows), drawn once so that C3 and every C1 can be
    fitted on IDENTICAL rows. Draw order matches corrector(), so C3 results are unchanged."""
    fg = np.repeat(fold, G)
    return {f: rng.choice(np.where(fg != f)[0], min(SUB, int((fg != f).sum())), replace=False)
            for f in np.unique(fg)}


def corrector(X, R, fold, rng=None, est=None, rows=None):
    """Gene-level corrector: fit R on calibration folds, predict held-out fold. Returns (U, G).
    rows: optional {fold: row indices} from subsample_rows() to share training rows across fits."""
    n, G = R.shape
    y, fg = R.ravel(), np.repeat(fold, G)
    p = np.empty(len(y))
    for f in np.unique(fg):
        tr = np.where(fg != f)[0]
        te = fg == f
        s = rows[f] if rows is not None else rng.choice(tr, min(SUB, len(tr)), replace=False)
        assert not np.isin(s, np.where(te)[0]).any()     # no held-out row is ever used for fitting
        mdl = est() if est else HistGradientBoostingRegressor(
            max_depth=6, max_iter=300, learning_rate=0.06, min_samples_leaf=50,
            l2_regularization=1.0, random_state=SEED)
        mdl.fit(X[s], y[s])
        p[te] = mdl.predict(X[te])
    return p.reshape(n, G)


def loo_gene_mean(R, pert):
    """Transductive per-gene mean residual of the OTHER perturbations (leave-one-perturbation-out).
    R is split-invariant, so units of the same perturbation in other splits are excluded too
    (revision 2026-09-27: the earlier version averaged over the 310 units and so included copies
    of the evaluated perturbation's own residual)."""
    P = pd.DataFrame(R).groupby(pert).first()                       # 122 x G, one row per perturbation
    loo = (P.sum(0).values[None, :] - P.values) / (len(P) - 1)
    return pd.DataFrame(loo, index=P.index).loc[pert].values


# ---------------------------------------------------------- evaluation
def unit_mse(pred, Y):
    return ((pred - Y) ** 2).mean(1)


def pmean(v, pert):
    """310 (split, perturbation) units -> 122 perturbation means (the paper's statistical unit)."""
    return pd.Series(v).groupby(pert).mean()


def boot(v, pert, nb=NBOOT, s=0):
    x = pmean(v, pert).values
    r = np.random.default_rng(s)
    b = [r.choice(x, len(x), replace=True).mean() for _ in range(nb)]
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def gperm(v, pert, nb=NPERM, s=0):
    """Grouped sign-flip permutation test over the 122 perturbation means (two-sided)."""
    x = pmean(v, pert).values
    r = np.random.default_rng(s)
    obs = x.mean()
    null = np.array([(x * r.choice([-1, 1], len(x))).mean() for _ in range(nb)])
    return float((np.abs(null) >= abs(obs)).mean())
