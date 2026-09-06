"""P3-A: does perturbation efficiency explain heterogeneity in model-vs-baseline advantage?

Statistical unit = PERTURBATION (n=122). Efficiency is a post-hoc stratification
variable computed from OBSERVED SINGLE-perturbation profiles (A, B) vs ctrl --
never given to any model, and measured on data other than the prediction target (AB).
"""
import json, time, os
import numpy as np, pandas as pd
from scipy import stats

OUT = 'experiments/p3a/outputs'
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(20260906)
LOG = []


def log(m):
    s = '[%s] %s' % (time.strftime('%H:%M:%S'), m)
    print(s, flush=True)
    LOG.append(s)


BASELINES = ['additive_model', 'no_change']
t0 = time.time()

log('loading analysis table')
t = pd.read_parquet(
    'experiments/p3b/outputs/analysis_table.parquet',
    columns=['seed', 'method', 'pert_group', 'gene_name', 'prediction', 'AB', 'A', 'B', 'ctrl', 'add'])
log('rows=%d methods=%s' % (len(t), sorted(t.method.unique())))

# ---------------- 1. perturbation metadata + efficiency -------------------
log('computing per-perturbation efficiency')
# ground truth is seed-invariant (verified: nunique==1 per (pert_group, gene_name)),
# but held-out doubles differ per seed, so dedupe rather than slicing one method/seed.
gt = (t[['pert_group', 'gene_name', 'AB', 'A', 'B', 'ctrl', 'add']]
      .drop_duplicates(['pert_group', 'gene_name'])
      .sort_values(['pert_group', 'gene_name']).reset_index(drop=True))
assert gt.groupby('pert_group').size().nunique() == 1, gt.groupby('pert_group').size().describe()


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


rows = []
for pg, d in gt.groupby('pert_group'):
    a, b, c, ab, ad = d.A.values, d.B.values, d.ctrl.values, d.AB.values, d['add'].values
    eff_a, eff_b = rms(a - c), rms(b - c)
    scale = float(stats.median_abs_deviation(np.r_[a - c, b - c], scale='normal')) or 1e-9
    rows.append(dict(
        pert_group=pg, gene_A=pg.split('+')[0], gene_B=pg.split('+')[1],
        eff_A=eff_a, eff_B=eff_b,
        efficiency=min(eff_a, eff_b),        # PRIMARY: a double is only as good as its weaker guide
        eff_mean=(eff_a + eff_b) / 2.0, eff_max=max(eff_a, eff_b),
        eff_frac_genes=float(np.mean(np.minimum(np.abs(a - c), np.abs(b - c)) > 2 * scale)),
        eff_obs_double=rms(ab - c),          # sensitivity only (uses prediction target)
        effect_magnitude=rms(ad - c),        # P3-B/P5 confound: RMS(A+B-2ctrl)
        obs_deviation=rms(ab - c),
        n_genes=len(d)))
meta = pd.DataFrame(rows).sort_values('efficiency').reset_index(drop=True)
meta.to_csv(OUT + '/perturbation_metadata.csv', index=False)

EFF_DEFS = ['efficiency', 'eff_mean', 'eff_max', 'eff_frac_genes', 'eff_obs_double']
cm = pd.DataFrame({a: {b: round(float(stats.spearmanr(meta[a], meta[b]).statistic), 4)
                       for b in EFF_DEFS + ['effect_magnitude']}
                   for a in EFF_DEFS + ['effect_magnitude']})
cm.to_csv(OUT + '/efficiency_definition_correlations.csv')
log('efficiency-definition Spearman matrix:\n' + cm.to_string())
r_ee = stats.spearmanr(meta.efficiency, meta.effect_magnitude)
log('PRIMARY efficiency vs effect_magnitude: rho=%.4f p=%.3g' % (r_ee.statistic, r_ee.pvalue))

NQ = 5
meta['stratum'] = pd.qcut(meta.efficiency.rank(method='first'), NQ,
                          labels=['Q%d' % (i + 1) for i in range(NQ)])
meta['em_stratum'] = pd.qcut(meta.effect_magnitude.rank(method='first'), NQ,
                             labels=['E%d' % (i + 1) for i in range(NQ)])
meta[['pert_group', 'efficiency', 'effect_magnitude', 'stratum', 'em_stratum']].to_csv(
    OUT + '/efficiency_strata.csv', index=False)
meta[['pert_group', 'gene_A', 'gene_B'] + EFF_DEFS + ['effect_magnitude', 'stratum']].to_csv(
    OUT + '/perturbation_efficiency.csv', index=False)
log('stratum sizes:\n' + meta.stratum.value_counts().sort_index().to_string())

# ---------------- 2. per (method, seed, perturbation) metrics -------------
log('computing per-method/seed/perturbation metrics')


def metrics(d):
    p, y = d.prediction.values, d.AB.values
    e = p - y
    sst = float(np.sum((y - y.mean()) ** 2))
    return pd.Series(dict(
        mse=float(np.mean(e ** 2)), mae=float(np.mean(np.abs(e))),
        pearson=float(stats.pearsonr(p, y).statistic) if p.std() > 0 else np.nan,
        r2=1 - float(np.sum(e ** 2)) / sst if sst > 0 else np.nan))


per = (t.sort_values(['method', 'seed', 'pert_group', 'gene_name'])
        .groupby(['method', 'seed', 'pert_group'], observed=True)
        .apply(metrics, include_groups=False).reset_index())
per = per.merge(meta[['pert_group', 'efficiency', 'effect_magnitude', 'stratum', 'em_stratum']],
                on='pert_group')
per.to_csv(OUT + '/per_seed_pert_metrics.csv', index=False)
log('per-(method,seed,pert) rows=%d' % len(per))

pp = per.groupby(['method', 'pert_group'], observed=True)[['mse', 'mae', 'pearson', 'r2']].mean().reset_index()
pp = pp.merge(meta[['pert_group', 'efficiency', 'effect_magnitude', 'stratum', 'em_stratum']], on='pert_group')

wide = pp.pivot(index='pert_group', columns='method', values='mse')
adv = pd.DataFrame(index=wide.index)
for base in BASELINES:
    for m in wide.columns:
        adv['%s__vs__%s' % (m, base)] = wide[base] - wide[m]
adv = adv.reset_index().merge(
    meta[['pert_group', 'efficiency', 'effect_magnitude', 'stratum', 'em_stratum']], on='pert_group')
adv.to_csv(OUT + '/model_vs_baseline.csv', index=False)

# ---------------- 3. efficiency-stratified tables -------------------------
log('stratified metrics')
strat = (pp.groupby(['method', 'stratum'], observed=True)
           .agg(n_pert=('mse', 'size'), mse=('mse', 'mean'), mae=('mae', 'mean'),
                pearson=('pearson', 'mean'), r2=('r2', 'mean'),
                efficiency=('efficiency', 'mean'), effect_magnitude=('effect_magnitude', 'mean'))
           .reset_index())
strat.to_csv(OUT + '/per_model_efficiency_metrics.csv', index=False)

crows = []
for m in sorted(pp.method.unique()):
    d = pp[pp.method == m]
    for var in ['efficiency', 'effect_magnitude']:
        s = stats.spearmanr(d[var], d.mse)
        crows.append(dict(method=m, x=var, y='mse', rho=s.statistic, p=s.pvalue, n=len(d)))
    for base in BASELINES:
        if m == base:
            continue
        a = adv['%s__vs__%s' % (m, base)]
        for var in ['efficiency', 'effect_magnitude']:
            s = stats.spearmanr(adv[var], a)
            crows.append(dict(method=m, x=var, y='advantage_vs_' + base,
                              rho=s.statistic, p=s.pvalue, n=len(adv)))
pd.DataFrame(crows).to_csv(OUT + '/efficiency_error_correlations.csv', index=False)

# ---------------- 4. effect-magnitude control -----------------------------
log('effect-magnitude control (partial correlation + 2D stratification + OLS)')


def partial_spearman(x, y, z):
    rx, ry, rz = stats.rankdata(x), stats.rankdata(y), stats.rankdata(z)
    ex = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
    ey = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    r = stats.pearsonr(ex, ey)
    return float(r.statistic), float(r.pvalue)


def zs(v):
    return (v - v.mean()) / v.std(ddof=0)


ctrl_rows = []
for m in sorted(pp.method.unique()):
    d = pp[pp.method == m]
    for base in BASELINES:
        if m == base:
            continue
        a = adv['%s__vs__%s' % (m, base)].values
        r_raw = stats.spearmanr(adv.efficiency, a)
        r_par, p_par = partial_spearman(adv.efficiency.values, a, adv.effect_magnitude.values)
        r_em = stats.spearmanr(adv.effect_magnitude, a)
        r_em_par, p_em_par = partial_spearman(adv.effect_magnitude.values, a, adv.efficiency.values)
        X = np.c_[np.ones(len(a)), zs(adv.efficiency.values), zs(adv.effect_magnitude.values)]
        beta = np.linalg.lstsq(X, a, rcond=None)[0]
        ctrl_rows.append(dict(
            method=m, baseline=base,
            rho_eff_raw=r_raw.statistic, p_eff_raw=r_raw.pvalue,
            rho_eff_partial_on_em=r_par, p_eff_partial_on_em=p_par,
            rho_em_raw=r_em.statistic, p_em_raw=r_em.pvalue,
            rho_em_partial_on_eff=r_em_par, p_em_partial_on_eff=p_em_par,
            ols_beta_efficiency=beta[1], ols_beta_effect_magnitude=beta[2]))
    r_raw = stats.spearmanr(d.efficiency, d.mse)
    r_par, p_par = partial_spearman(d.efficiency.values, d.mse.values, d.effect_magnitude.values)
    r_em = stats.spearmanr(d.effect_magnitude, d.mse)
    r_em_par, p_em_par = partial_spearman(d.effect_magnitude.values, d.mse.values, d.efficiency.values)
    ctrl_rows.append(dict(
        method=m, baseline='(mse)',
        rho_eff_raw=r_raw.statistic, p_eff_raw=r_raw.pvalue,
        rho_eff_partial_on_em=r_par, p_eff_partial_on_em=p_par,
        rho_em_raw=r_em.statistic, p_em_raw=r_em.pvalue,
        rho_em_partial_on_eff=r_em_par, p_em_partial_on_eff=p_em_par))
pd.DataFrame(ctrl_rows).to_csv(OUT + '/effect_size_control.csv', index=False)

meta3 = meta.copy()
meta3['eff_t'] = pd.qcut(meta3.efficiency.rank(method='first'), 3, labels=['low', 'mid', 'high'])
meta3['em_t'] = pd.qcut(meta3.effect_magnitude.rank(method='first'), 3, labels=['low', 'mid', 'high'])
adv2 = adv.drop(columns=['stratum', 'em_stratum']).merge(meta3[['pert_group', 'eff_t', 'em_t']], on='pert_group')
cells = []
for m in sorted(pp.method.unique()):
    for base in BASELINES:
        if m == base:
            continue
        col = '%s__vs__%s' % (m, base)
        g = adv2.groupby(['em_t', 'eff_t'], observed=True)[col].agg(['size', 'mean']).reset_index()
        g['method'] = m
        g['baseline'] = base
        cells.append(g.rename(columns={'size': 'n_pert', 'mean': 'advantage'}))
pd.concat(cells).to_csv(OUT + '/effect_size_control_2d.csv', index=False)

# ---------------- 5. bootstrap CI by perturbation -------------------------
log('bootstrap CIs (2000 reps, perturbation-level)')
NB = 2000
boot = []
strata = ['Q%d' % (i + 1) for i in range(NQ)]
pg_by_stratum = {s: meta.loc[meta.stratum == s, 'pert_group'].values for s in strata}
for m in sorted(pp.method.unique()):
    d = pp[pp.method == m].set_index('pert_group')
    for s in strata:
        v = d.loc[pg_by_stratum[s], 'mse'].values
        idx = RNG.integers(0, len(v), (NB, len(v)))
        bs = v[idx].mean(axis=1)
        boot.append(dict(method=m, baseline='', stratum=s, quantity='mse', n_pert=len(v),
                         estimate=v.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
    for base in BASELINES:
        if m == base:
            continue
        a = adv.set_index('pert_group')['%s__vs__%s' % (m, base)]
        for s in strata:
            v = a.loc[pg_by_stratum[s]].values
            idx = RNG.integers(0, len(v), (NB, len(v)))
            bs = v[idx].mean(axis=1)
            boot.append(dict(method=m, baseline=base, stratum=s, quantity='advantage', n_pert=len(v),
                             estimate=v.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
pd.DataFrame(boot).to_csv(OUT + '/bootstrap_ci.csv', index=False)

# ---------------- 6. null / negative controls -----------------------------
log('null controls (shuffled efficiency, random strata, effect-size strata)')
NPERM = 1000
null_rows = []
eff = adv.efficiency.values
em = adv.effect_magnitude.values
stratum_vec = adv.stratum.values
base_grp = np.repeat(np.arange(NQ), int(np.ceil(len(eff) / NQ)))[:len(eff)]
perm_eff = [RNG.permutation(eff) for _ in range(NPERM)]
perm_grp = [RNG.permutation(base_grp) for _ in range(NPERM)]
for m in sorted(pp.method.unique()):
    for base in BASELINES:
        if m == base:
            continue
        a = adv['%s__vs__%s' % (m, base)].values
        obs = stats.spearmanr(eff, a).statistic
        perm = np.array([stats.spearmanr(pe, a).statistic for pe in perm_eff])
        p_emp = (np.sum(np.abs(perm) >= abs(obs)) + 1) / (NPERM + 1)
        rand_spread = np.array([np.ptp([a[g == k].mean() for k in range(NQ)]) for g in perm_grp])
        obs_spread = np.ptp([a[stratum_vec == s].mean() for s in strata])
        null_rows.append(dict(
            method=m, baseline=base,
            rho_efficiency_obs=obs, perm_null_mean=perm.mean(), perm_null_sd=perm.std(),
            p_permutation=p_emp,
            stratum_range_obs=obs_spread,
            stratum_range_random_p95=np.percentile(rand_spread, 95),
            p_random_strata=(np.sum(rand_spread >= obs_spread) + 1) / (NPERM + 1),
            rho_effect_magnitude_obs=stats.spearmanr(em, a).statistic))
pd.DataFrame(null_rows).to_csv(OUT + '/shuffled_control.csv', index=False)

es = (adv.melt(id_vars=['pert_group', 'em_stratum'],
               value_vars=[c for c in adv.columns if '__vs__' in c],
               var_name='pair', value_name='advantage')
        .groupby(['pair', 'em_stratum'], observed=True)['advantage']
        .agg(['size', 'mean']).reset_index())
es.to_csv(OUT + '/effect_size_stratification_control.csv', index=False)

rep = per.groupby(['method', 'seed', 'stratum'], observed=True)['mse'].mean().reset_index()
rep.to_csv(OUT + '/replicate_seed_control.csv', index=False)
seed_cons = []
for m in sorted(per.method.unique()):
    d = per[per.method == m]
    rhos = [stats.spearmanr(x.efficiency, x.mse).statistic for _, x in d.groupby('seed')]
    seed_cons.append(dict(method=m, mean_rho=float(np.mean(rhos)),
                          min_rho=float(np.min(rhos)), max_rho=float(np.max(rhos))))
pd.DataFrame(seed_cons).to_csv(OUT + '/replicate_consistency.csv', index=False)

# ---------------- 7. config + log ----------------------------------------
json.dump(dict(
    experiment='P3-A perturbation efficiency',
    date=time.strftime('%Y-%m-%d %H:%M:%S'),
    source_table='experiments/p3b/outputs/analysis_table.parquet',
    dataset='norman_from_scfoundation (Ahlmann-Eltze Nature Methods 2025 archive)',
    n_perturbations=int(meta.shape[0]), n_genes=int(meta.n_genes.iloc[0]),
    n_seeds=int(t.seed.nunique()), methods=sorted(t.method.unique()), baselines=BASELINES,
    primary_efficiency='min(RMS(A-ctrl), RMS(B-ctrl)) over 1000 readout genes',
    efficiency_rationale=('computed from observed SINGLE-perturbation profiles, not from the '
                          'prediction target AB; never an input to any model'),
    target_gene_efficiency_available=False,
    target_gene_note=('only 4/68 perturbed genes are among the 1000 readout genes, so '
                      'target-knockdown efficiency is uncomputable in this coordinate system'),
    strata='equal-n quintiles over perturbations', n_bootstrap=NB, n_permutation=NPERM,
    statistical_unit='perturbation (seeds averaged within perturbation)', seed=20260906,
), open(OUT + '/run_config.json', 'w'), indent=2)
log('done in %.1fs' % (time.time() - t0))
open(OUT + '/run_log.txt', 'w').write('\n'.join(LOG) + '\n')
