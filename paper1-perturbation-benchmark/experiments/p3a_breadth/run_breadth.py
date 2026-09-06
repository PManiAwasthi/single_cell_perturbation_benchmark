"""P3-A* CONFIRMATORY: does response BREADTH carry information beyond response MAGNITUDE?

Breadth definition is FIXED and copied verbatim from experiments/p3a/run_p3a.py:50,56.
Statistical unit = PERTURBATION (n=122). No leakage: breadth uses only the observed
SINGLE profiles A and B vs ctrl -- never AB, never a prediction, never an error, never a label.
"""
import json, os, time
import numpy as np, pandas as pd
from scipy import stats

OUT = 'experiments/p3a_breadth/outputs'
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(20260906)
LOG = []


def log(m):
    s = '[%s] %s' % (time.strftime('%H:%M:%S'), m)
    print(s, flush=True)
    LOG.append(s)


BASELINES = ['no_change', 'additive_model']
DEEP = ['geneformer', 'gears', 'scgpt', 'scfoundation', 'scbert', 'uce', 'cpa']
NPERM, NBOOT = 5000, 2000
t0 = time.time()

log('loading analysis table')
t = pd.read_parquet('experiments/p3b/outputs/analysis_table.parquet',
                    columns=['seed', 'method', 'pert_group', 'gene_name', 'prediction',
                             'AB', 'A', 'B', 'ctrl', 'add'])
METHODS = sorted(t.method.unique())
log('rows=%d methods=%s seeds=%s' % (len(t), METHODS, sorted(t.seed.unique())))

# ---------------- 1. FIXED breadth + magnitude (verbatim P3-A) ------------
log('computing breadth (FIXED P3-A definition) and magnitude')
gt = (t[['pert_group', 'gene_name', 'AB', 'A', 'B', 'ctrl', 'add']]
      .drop_duplicates(['pert_group', 'gene_name'])
      .sort_values(['pert_group', 'gene_name']).reset_index(drop=True))
assert gt.groupby('pert_group').size().nunique() == 1


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


rows = []
for pg, d in gt.groupby('pert_group'):
    a, b, c, ad = d.A.values, d.B.values, d.ctrl.values, d['add'].values
    # --- VERBATIM from experiments/p3a/run_p3a.py lines 50 & 56 ---
    scale = float(stats.median_abs_deviation(np.r_[a - c, b - c], scale='normal')) or 1e-9
    breadth = float(np.mean(np.minimum(np.abs(a - c), np.abs(b - c)) > 2 * scale))
    # --------------------------------------------------------------
    rows.append(dict(pert_group=pg, breadth=breadth, mad_scale=scale,
                     n_genes_responding=int(round(breadth * len(d))),
                     magnitude=rms(ad - c),                       # PRIMARY control: RMS(A+B-2ctrl)
                     eff_mean=(rms(a - c) + rms(b - c)) / 2.0,    # secondary/stricter control
                     eff_min=min(rms(a - c), rms(b - c))))
meta = pd.DataFrame(rows)
log('breadth: min=%.4f med=%.4f max=%.4f  (n genes responding: %d..%d of 1000)' %
    (meta.breadth.min(), meta.breadth.median(), meta.breadth.max(),
     meta.n_genes_responding.min(), meta.n_genes_responding.max()))
for v in ['magnitude', 'eff_mean', 'eff_min']:
    r = stats.spearmanr(meta.breadth, meta[v])
    log('  rho(breadth, %s) = %.4f (p=%.3g)' % (v, r.statistic, r.pvalue))

# ---------------- 2. per-perturbation errors and advantages ---------------
log('per (method, seed, perturbation) MSE')


def mse_of(d):
    return float(np.mean((d.prediction.values - d.AB.values) ** 2))


per = (t.sort_values(['method', 'seed', 'pert_group', 'gene_name'])
        .groupby(['method', 'seed', 'pert_group'], observed=True)
        .apply(mse_of, include_groups=False).rename('mse').reset_index())
per = per.merge(meta, on='pert_group')
pp = per.groupby(['method', 'pert_group'], observed=True)['mse'].mean().reset_index().merge(meta, on='pert_group')
wide = pp.pivot(index='pert_group', columns='method', values='mse')
D = meta.set_index('pert_group').loc[wide.index]
BR, MG, MN = D.breadth.values, D.magnitude.values, D.eff_mean.values
N = len(BR)
log('n perturbations = %d' % N)


def advantage(method, base):
    return (wide[base] - wide[method]).values


# ---------------- 3. primary: partial correlation -------------------------
log('primary partial-correlation test (perm=%d, boot=%d)' % (NPERM, NBOOT))


def presid(x, z):
    """rank-residualise x on z."""
    rx, rz = stats.rankdata(x), stats.rankdata(z)
    return rx - np.polyval(np.polyfit(rz, rx, 1), rz)


def pspear(x, y, z):
    r = stats.pearsonr(presid(x, z), presid(y, z))
    return float(r.statistic), float(r.pvalue)


# strata used by the strict within-magnitude null and the matched analysis
mg_q = pd.qcut(pd.Series(MG).rank(method='first'), 5, labels=False).values
perm_plain = [RNG.permutation(N) for _ in range(NPERM)]
perm_within = []
for _ in range(NPERM):
    idx = np.arange(N)
    for k in range(5):
        m = mg_q == k
        idx[m] = RNG.permutation(idx[m])
    perm_within.append(idx)
boot_idx = [RNG.integers(0, N, N) for _ in range(NBOOT)]

prim, permrows, bootrows = [], [], []
for m in METHODS:
    outcomes = [('mse', wide[m].values)]
    for base in BASELINES:
        if m != base:
            outcomes.append(('advantage_vs_' + base, advantage(m, base)))
    for oname, y in outcomes:
        raw = stats.spearmanr(BR, y)
        par, ppar = pspear(BR, y, MG)
        par2, ppar2 = pspear(BR, y, MN)
        rho_mg = stats.spearmanr(MG, y)
        par_mg, p_par_mg = pspear(MG, y, BR)
        # permutation nulls
        nul_p = np.array([stats.pearsonr(presid(BR[i], MG[i]), presid(y, MG))[0] for i in perm_plain])
        nul_w = np.array([stats.pearsonr(presid(BR[i], MG), presid(y, MG))[0] for i in perm_within])
        # bootstrap on the partial correlation
        bs = np.array([pspear(BR[i], y[i], MG[i])[0] for i in boot_idx])
        prim.append(dict(
            method=m, outcome=oname, n=N,
            rho_breadth_raw=raw.statistic, p_raw=raw.pvalue,
            rho_breadth_partial_on_magnitude=par, p_partial=ppar,
            boot_lo=np.percentile(bs, 2.5), boot_hi=np.percentile(bs, 97.5),
            p_perm_shuffled=(np.sum(np.abs(nul_p) >= abs(par)) + 1) / (NPERM + 1),
            p_perm_within_magnitude=(np.sum(np.abs(nul_w) >= abs(par)) + 1) / (NPERM + 1),
            rho_breadth_partial_on_eff_mean=par2, p_partial_eff_mean=ppar2,
            rho_magnitude_raw=rho_mg.statistic, rho_magnitude_partial_on_breadth=par_mg,
            p_magnitude_partial=p_par_mg))
        permrows.append(dict(method=m, outcome=oname, null='shuffled_breadth',
                             null_mean=nul_p.mean(), null_sd=nul_p.std(),
                             null_p025=np.percentile(nul_p, 2.5), null_p975=np.percentile(nul_p, 97.5),
                             observed=par))
        permrows.append(dict(method=m, outcome=oname, null='within_magnitude_shuffle',
                             null_mean=nul_w.mean(), null_sd=nul_w.std(),
                             null_p025=np.percentile(nul_w, 2.5), null_p975=np.percentile(nul_w, 97.5),
                             observed=par))
        bootrows.append(dict(method=m, outcome=oname, statistic='partial_rho',
                             estimate=par, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                             boot_mean=bs.mean(), boot_sd=bs.std(), n_boot=NBOOT))
prim = pd.DataFrame(prim)


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = np.empty_like(p)
    q[o] = np.minimum.accumulate((p[o] * len(p) / (np.arange(len(p)) + 1))[::-1])[::-1]
    return np.minimum(q, 1)


for oc in prim.outcome.unique():
    m = prim.outcome == oc
    prim.loc[m, 'q_perm_within_magnitude_BH'] = bh(prim.loc[m, 'p_perm_within_magnitude'].values)
prim.to_csv(OUT + '/breadth_primary.csv', index=False)
prim[['method', 'outcome', 'n', 'rho_breadth_raw', 'p_raw',
      'rho_breadth_partial_on_magnitude', 'p_partial', 'boot_lo', 'boot_hi',
      'p_perm_shuffled', 'p_perm_within_magnitude', 'q_perm_within_magnitude_BH']].to_csv(
    OUT + '/breadth_partial_correlation.csv', index=False)
pd.DataFrame(permrows).to_csv(OUT + '/breadth_permutation.csv', index=False)
pd.DataFrame(bootrows).to_csv(OUT + '/breadth_bootstrap.csv', index=False)

# ---------------- 4. cross-validated prediction ---------------------------
log('cross-validated magnitude-only vs magnitude+breadth (%d-rep 5-fold)' % 10)


def cv_scores(X, y, folds):
    """out-of-sample predictions for a linear model; z-scoring fit on TRAIN only."""
    pred = np.empty(len(y))
    for tr, te in folds:
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd[sd == 0] = 1
        Xtr = np.c_[np.ones(len(tr)), (X[tr] - mu) / sd]
        Xte = np.c_[np.ones(len(te)), (X[te] - mu) / sd]
        beta = np.linalg.lstsq(Xtr, y[tr], rcond=None)[0]
        pred[te] = Xte @ beta
    return pred


def make_folds(n, k, rng):
    idx = rng.permutation(n)
    parts = np.array_split(idx, k)
    return [(np.setdiff1d(idx, p), p) for p in parts]


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


NREP, K = 10, 5
cv_rows = []
X1 = np.c_[MG]
X2 = np.c_[MG, BR]
for m in METHODS:
    outcomes = [('mse', wide[m].values)]
    for base in BASELINES:
        if m != base:
            outcomes.append(('advantage_vs_' + base, advantage(m, base)))
    for oname, y in outcomes:
        rng = np.random.default_rng(11)
        s1, s2, d_r2 = [], [], []
        for _ in range(NREP):
            folds = make_folds(N, K, rng)
            p1, p2 = cv_scores(X1, y, folds), cv_scores(X2, y, folds)
            s1.append((r2(y, p1), np.mean(np.abs(y - p1)), stats.spearmanr(y, p1).statistic))
            s2.append((r2(y, p2), np.mean(np.abs(y - p2)), stats.spearmanr(y, p2).statistic))
        s1, s2 = np.array(s1), np.array(s2)
        # bootstrap CI on the CV R2 gain (resample perturbations, redo one 5-fold CV)
        gains = []
        rngb = np.random.default_rng(23)
        for _ in range(500):
            i = rngb.integers(0, N, N)
            f = make_folds(N, K, rngb)
            yb = y[i]
            g1 = cv_scores(X1[i], yb, f)
            g2 = cv_scores(X2[i], yb, f)
            gains.append(r2(yb, g2) - r2(yb, g1))
        gains = np.array(gains)
        cv_rows.append(dict(
            method=m, outcome=oname, n=N, n_rep=NREP, k_fold=K,
            r2_magnitude=s1[:, 0].mean(), r2_magnitude_breadth=s2[:, 0].mean(),
            delta_r2=s2[:, 0].mean() - s1[:, 0].mean(),
            delta_r2_boot_lo=np.percentile(gains, 2.5), delta_r2_boot_hi=np.percentile(gains, 97.5),
            delta_r2_boot_frac_positive=float((gains > 0).mean()),
            mae_magnitude=s1[:, 1].mean(), mae_magnitude_breadth=s2[:, 1].mean(),
            delta_mae=s2[:, 1].mean() - s1[:, 1].mean(),
            spearman_magnitude=s1[:, 2].mean(), spearman_magnitude_breadth=s2[:, 2].mean(),
            delta_spearman=s2[:, 2].mean() - s1[:, 2].mean()))
cv = pd.DataFrame(cv_rows)
cv.to_csv(OUT + '/breadth_cv_comparison.csv', index=False)

# ---------------- 5. matched-magnitude analysis ---------------------------
log('matched-magnitude test (breadth split within magnitude quintiles)')
match_rows = []
for m in METHODS:
    outcomes = [('mse', wide[m].values)]
    for base in BASELINES:
        if m != base:
            outcomes.append(('advantage_vs_' + base, advantage(m, base)))
    for oname, y in outcomes:
        diffs, ns = [], []
        for k in range(5):
            sel = np.flatnonzero(mg_q == k)
            med = np.median(BR[sel])
            hi, lo = sel[BR[sel] > med], sel[BR[sel] <= med]
            if len(hi) < 3 or len(lo) < 3:
                continue
            diffs.append(y[hi].mean() - y[lo].mean())
            ns.append((len(lo), len(hi)))
            match_rows.append(dict(method=m, outcome=oname, magnitude_stratum='M%d' % (k + 1),
                                   n_low_breadth=len(lo), n_high_breadth=len(hi),
                                   mean_low_breadth=y[lo].mean(), mean_high_breadth=y[hi].mean(),
                                   diff_high_minus_low=y[hi].mean() - y[lo].mean(),
                                   mean_magnitude=MG[sel].mean(),
                                   mean_breadth_low=BR[lo].mean(), mean_breadth_high=BR[hi].mean()))
        # pooled within-stratum estimate + bootstrap (resample perturbations within stratum)
        pooled = float(np.mean(diffs))
        bs = []
        for _ in range(NBOOT):
            dd = []
            for k in range(5):
                sel = np.flatnonzero(mg_q == k)
                med = np.median(BR[sel])
                hi, lo = sel[BR[sel] > med], sel[BR[sel] <= med]
                if len(hi) < 3 or len(lo) < 3:
                    continue
                dd.append(y[hi[RNG.integers(0, len(hi), len(hi))]].mean()
                          - y[lo[RNG.integers(0, len(lo), len(lo))]].mean())
            bs.append(np.mean(dd))
        bs = np.array(bs)
        match_rows.append(dict(method=m, outcome=oname, magnitude_stratum='POOLED',
                               n_low_breadth=sum(a for a, _ in ns), n_high_breadth=sum(b for _, b in ns),
                               diff_high_minus_low=pooled,
                               boot_lo=np.percentile(bs, 2.5), boot_hi=np.percentile(bs, 97.5),
                               boot_frac_positive=float((bs > 0).mean())))
pd.DataFrame(match_rows).to_csv(OUT + '/breadth_matched_magnitude.csv', index=False)

# ---------------- 6. per-seed replication ---------------------------------
log('per-seed replication (perturbations held out in that seed)')
seed_rows = []
for m in METHODS:
    for s in sorted(per.seed.unique()):
        d = per[(per.method == m) & (per.seed == s)]
        pgs = d.pert_group.values
        y_mse = d.mse.values
        br, mg = d.breadth.values, d.magnitude.values
        row = dict(method=m, seed=int(s), n=len(d))
        raw = stats.spearmanr(br, y_mse)
        row.update(outcome='mse', rho_raw=raw.statistic, p_raw=raw.pvalue)
        row['rho_partial'], row['p_partial'] = pspear(br, y_mse, mg)
        seed_rows.append(dict(row))
        for base in BASELINES:
            if m == base:
                continue
            yb = (per[(per.method == base) & (per.seed == s)].set_index('pert_group').loc[pgs, 'mse'].values
                  - y_mse)
            raw = stats.spearmanr(br, yb)
            r2v, p2v = pspear(br, yb, mg)
            seed_rows.append(dict(method=m, seed=int(s), n=len(d), outcome='advantage_vs_' + base,
                                  rho_raw=raw.statistic, p_raw=raw.pvalue,
                                  rho_partial=r2v, p_partial=p2v))
seed_df = pd.DataFrame(seed_rows)
seed_df.to_csv(OUT + '/breadth_per_seed.csv', index=False)
cons = (seed_df.groupby(['method', 'outcome'])
        .agg(n_seeds=('seed', 'size'), mean_rho_raw=('rho_raw', 'mean'),
             mean_rho_partial=('rho_partial', 'mean'),
             min_rho_partial=('rho_partial', 'min'), max_rho_partial=('rho_partial', 'max'),
             n_seeds_positive=('rho_partial', lambda v: int((v > 0).sum())),
             n_seeds_p05=('p_partial', lambda v: int((v < 0.05).sum()))).reset_index())
cons.to_csv(OUT + '/breadth_model_comparison.csv', index=False)

# ---------------- 7. null controls ----------------------------------------
log('null controls')
null_rows = []
for m in METHODS:
    for base in BASELINES:
        if m == base:
            continue
        y = advantage(m, base)
        obs, _ = pspear(BR, y, MG)
        n1 = np.array([pspear(BR[i], y, MG)[0] for i in perm_plain[:2000]])
        n2 = np.array([pspear(BR[i], y, MG)[0] for i in perm_within[:2000]])
        # random grouping: 5 random groups, spread of group-mean advantage
        rg = np.array([np.ptp([y[g == k].mean() for k in range(5)])
                       for g in [RNG.permutation(np.repeat(np.arange(5), int(np.ceil(N / 5)))[:N])
                                 for _ in range(2000)]])
        bq = pd.qcut(pd.Series(BR).rank(method='first'), 5, labels=False).values
        obs_spread = np.ptp([y[bq == k].mean() for k in range(5)])
        cvr = cv[(cv.method == m) & (cv.outcome == 'advantage_vs_' + base)].iloc[0]
        null_rows.append(dict(
            method=m, outcome='advantage_vs_' + base, observed_partial_rho=obs,
            shuffled_breadth_null_mean=n1.mean(), shuffled_breadth_null_sd=n1.std(),
            p_shuffled=(np.sum(np.abs(n1) >= abs(obs)) + 1) / 2001,
            within_magnitude_null_mean=n2.mean(), within_magnitude_null_sd=n2.std(),
            p_within_magnitude=(np.sum(np.abs(n2) >= abs(obs)) + 1) / 2001,
            breadth_quintile_range_obs=obs_spread,
            random_grouping_range_p95=np.percentile(rg, 95),
            p_random_grouping=(np.sum(rg >= obs_spread) + 1) / 2001,
            magnitude_only_cv_r2=cvr.r2_magnitude,
            magnitude_plus_breadth_cv_r2=cvr.r2_magnitude_breadth))
pd.DataFrame(null_rows).to_csv(OUT + '/breadth_null_controls.csv', index=False)

# ---------------- 8. manifests -------------------------------------------
meta.to_csv(OUT + '/perturbation_breadth.csv', index=False)
json.dump(dict(
    source_table='experiments/p3b/outputs/analysis_table.parquet',
    dataset='norman_from_scfoundation (Ahlmann-Eltze Nature Methods 2025 archive)',
    n_perturbations=int(N), n_genes=1000, n_seeds=int(t.seed.nunique()), methods=METHODS,
    breadth_definition_source='experiments/p3a/run_p3a.py lines 50 and 56, copied verbatim',
    breadth_formula=('scale = median_abs_deviation(concat(A-ctrl, B-ctrl), scale="normal"); '
                     'breadth = mean( min(|A-ctrl|, |B-ctrl|) > 2*scale )'),
    breadth_threshold='2 x normal-scaled MAD, computed per perturbation over both singles pooled',
    magnitude_definition='RMS(A + B - 2*ctrl)  [PRIMARY control, identical to P3-A effect_magnitude]',
    secondary_magnitude_control='eff_mean = (RMS(A-ctrl) + RMS(B-ctrl))/2  [stricter, reported alongside]',
    leakage_audit=dict(uses_AB_observed=False, uses_predictions=False, uses_prediction_error=False,
                       uses_interaction_labels=False, used_as_model_input=False,
                       note='breadth is computed only from observed single-perturbation profiles A, B and ctrl'),
    statistical_unit='perturbation; seeds averaged within perturbation for the pooled tests',
    n_permutation=NPERM, n_bootstrap=NBOOT, cv='10 repeats of 5-fold, z-scoring fit on train folds only',
    multiplicity='Benjamini-Hochberg across methods within each outcome',
    rng_seed=20260906,
), open(OUT + '/breadth_data_manifest.json', 'w'), indent=2)
json.dump(dict(experiment='P3-A* response breadth confirmatory',
               date=time.strftime('%Y-%m-%d %H:%M:%S'),
               hypothesis_H1='breadth is positively associated with model-vs-baseline advantage after controlling for magnitude',
               primary_outcomes=['advantage_vs_no_change', 'advantage_vs_additive_model'],
               baselines_kept_separate=True,
               breadth_definition_fixed=True, thresholds_explored=1,
               elapsed_s=round(time.time() - t0, 1)),
          open(OUT + '/run_config.json', 'w'), indent=2)
log('done in %.1fs' % (time.time() - t0))
open(OUT + '/run_log.txt', 'w').write('\n'.join(LOG) + '\n')
