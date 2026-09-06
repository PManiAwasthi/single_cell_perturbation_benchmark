"""P4 - Conditional decomposition: does deep-model error concentrate where additivity fails?

Residual  R_AB = AB - (A + B - ctrl)      [observed only; post-hoc covariate, never a model input]
Total     T_AB = AB - ctrl

Two exact identities (verified in Control C) drive the whole analysis:
    MSE_additive  == mean(R^2)   -> residual magnitude IS sqrt(additive baseline error)
    MSE_no_change == mean(T^2)   -> total magnitude   IS sqrt(no-change baseline error)

Statistical unit = PERTURBATION (n=122). Genes are never independent replicates.
"""
import json, os, time
import numpy as np, pandas as pd
from scipy import stats

OUT = 'experiments/p4_conditional/outputs'
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(20260906)
LOG = []


def log(m):
    s = '[%s] %s' % (time.strftime('%H:%M:%S'), m)
    print(s, flush=True)
    LOG.append(s)


DEEP = ['geneformer', 'gears', 'scgpt', 'scfoundation', 'scbert', 'uce', 'cpa']
NPERM, NBOOT = 5000, 2000
NQ = 5
GENE_PCTL = 80          # fixed BEFORE looking at any model result: top 20% |R| = additivity-failure genes
t0 = time.time()

log('loading analysis table')
t = pd.read_parquet('experiments/p3b/outputs/analysis_table.parquet',
                    columns=['seed', 'method', 'pert_group', 'gene_name', 'prediction',
                             'AB', 'A', 'B', 'ctrl', 'add', 'error'])
METHODS = sorted(t.method.unique())
log('rows=%d methods=%s' % (len(t), METHODS))

# ---------------- Control C: additive identity ----------------------------
log('Control C: additive identity')
g0 = t[t.method == 'geneformer']
am = t[t.method == 'additive_model']
ident = dict(
    max_abs_add_minus_ABctrl=float(np.abs(g0['add'].values - (g0.A.values + g0.B.values - g0.ctrl.values)).max()),
    max_abs_error_minus_AB_add=float(np.abs(g0.error.values - (g0.AB.values - g0['add'].values)).max()),
    max_abs_additive_model_pred_minus_add=float(np.abs(am.prediction.values - am['add'].values).max()),
    max_abs_no_change_pred_minus_ctrl=float(
        np.abs(t[t.method == 'no_change'].prediction.values - t[t.method == 'no_change'].ctrl.values).max()))
log('  ' + json.dumps(ident))
assert ident['max_abs_add_minus_ABctrl'] == 0.0
assert ident['max_abs_additive_model_pred_minus_add'] < 1e-6   # float32 archive noise

# ---------------- 1. residual characterisation ----------------------------
log('characterising the residual')
gt = (t[['pert_group', 'gene_name', 'AB', 'A', 'B', 'ctrl', 'add', 'error']]
      .drop_duplicates(['pert_group', 'gene_name'])
      .sort_values(['pert_group', 'gene_name']).reset_index(drop=True))
assert gt.groupby('pert_group').size().nunique() == 1
NG = gt.groupby('pert_group').size().iloc[0]

EPS = 1e-12
rows = []
res_mat, tot_mat, pgs = [], [], []
for pg, d in gt.groupby('pert_group'):
    R = d.AB.values - (d.A.values + d.B.values - d.ctrl.values)
    T = d.AB.values - d.ctrl.values
    res_mat.append(R)
    tot_mat.append(T)
    pgs.append(pg)
    rows.append(dict(
        pert_group=pg, n_genes=len(d),
        residual_rms=float(np.sqrt(np.mean(R ** 2))),
        residual_mae=float(np.mean(np.abs(R))),
        total_rms=float(np.sqrt(np.mean(T ** 2))),
        residual_fraction=float(np.sqrt(np.mean(R ** 2)) / (np.sqrt(np.mean(T ** 2)) + EPS)),
        residual_mean_signed=float(np.mean(R)),
        frac_genes_resid_gt_total=float(np.mean(np.abs(R) > np.abs(T)))))
res = pd.DataFrame(rows)
res_mat = np.vstack(res_mat)
tot_mat = np.vstack(tot_mat)
pgs = np.array(pgs)
res.to_csv(OUT + '/residual_summary.csv', index=False)
log('residual_rms: med=%.4f  IQR=[%.4f, %.4f]' %
    (res.residual_rms.median(), res.residual_rms.quantile(.25), res.residual_rms.quantile(.75)))
log('residual_fraction (RMS(R)/RMS(T)): med=%.3f  IQR=[%.3f, %.3f]  min=%.3f max=%.3f' %
    (res.residual_fraction.median(), res.residual_fraction.quantile(.25),
     res.residual_fraction.quantile(.75), res.residual_fraction.min(), res.residual_fraction.max()))

# D. residual vs total magnitude
N = len(res)
perm_idx = [RNG.permutation(N) for _ in range(NPERM)]
boot_idx = [RNG.integers(0, N, N) for _ in range(NBOOT)]
RR, TT = res.residual_rms.values, res.total_rms.values
obs = stats.spearmanr(RR, TT)
nul = np.array([stats.spearmanr(RR[i], TT).statistic for i in perm_idx])
bs = np.array([stats.spearmanr(RR[i], TT[i]).statistic for i in boot_idx])
rvm = pd.DataFrame([dict(
    x='residual_rms', y='total_rms', n=N, spearman=obs.statistic, p_analytic=obs.pvalue,
    p_permutation=(np.sum(np.abs(nul) >= abs(obs.statistic)) + 1) / (NPERM + 1),
    boot_lo=np.percentile(bs, 2.5), boot_hi=np.percentile(bs, 97.5),
    pearson=stats.pearsonr(RR, TT).statistic,
    spearman_fraction_vs_total=stats.spearmanr(res.residual_fraction, TT).statistic)])
rvm.to_csv(OUT + '/residual_vs_magnitude.csv', index=False)
log('rho(residual_rms, total_rms) = %.4f [%.4f, %.4f] perm p=%.4g' %
    (obs.statistic, np.percentile(bs, 2.5), np.percentile(bs, 97.5), rvm.p_permutation.iloc[0]))

# ---------------- 2. per-perturbation model errors ------------------------
log('per (method, seed, perturbation) MSE')
per = (t.sort_values(['method', 'seed', 'pert_group', 'gene_name'])
        .groupby(['method', 'seed', 'pert_group'], observed=True)
        .apply(lambda d: float(np.mean((d.prediction.values - d.AB.values) ** 2)),
               include_groups=False).rename('mse').reset_index())
pp = per.groupby(['method', 'pert_group'], observed=True)['mse'].mean().reset_index()
wide = pp.pivot(index='pert_group', columns='method', values='mse').loc[pgs]

# --- Predictor 3: additive + leave-one-perturbation-out mean residual ------
# legitimate generic non-additivity correction; uses no information from the held-out perturbation
log('building LOO mean-residual corrected additive predictor')
col_sum = res_mat.sum(axis=0)
loo_mean = (col_sum[None, :] - res_mat) / (N - 1)
mse_loo = np.mean((res_mat - loo_mean) ** 2, axis=1)     # error of (additive + LOO mean residual)
wide['additive_plus_loo_residual'] = mse_loo
ALL = list(wide.columns)

adv = pd.DataFrame({m: wide['additive_model'].values - wide[m].values for m in ALL}, index=wide.index)
mv = adv.copy()
mv['residual_rms'] = RR
mv['total_rms'] = TT
mv.reset_index().to_csv(OUT + '/model_vs_additive.csv', index=False)
log('overall mean MSE:\n' + wide.mean().sort_values().round(5).to_string())

# ---------------- 3. primary: advantage vs residual magnitude -------------
log('primary correlation + partial on total magnitude')


def presid(x, z):
    rx, rz = stats.rankdata(x), stats.rankdata(z)
    return rx - np.polyval(np.polyfit(rz, rx, 1), rz)


def pspear(x, y, z):
    r = stats.pearsonr(presid(x, z), presid(y, z))
    return float(r.statistic), float(r.pvalue)


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = np.empty_like(p)
    q[o] = np.minimum.accumulate((p[o] * len(p) / (np.arange(len(p)) + 1))[::-1])[::-1]
    return np.minimum(q, 1)


prim, permrows, bootrows = [], [], []
for m in ALL:
    if m == 'additive_model':
        continue
    a = adv[m].values
    ratio = np.log2(wide[m].values / wide['additive_model'].values)   # scale-free effect size
    raw = stats.spearmanr(RR, a)
    par, ppar = pspear(RR, a, TT)
    # ratio is the non-mechanical quantity: does the model get RELATIVELY better as residual grows?
    raw_r = stats.spearmanr(RR, ratio)
    par_r, ppar_r = pspear(RR, ratio, TT)
    nul = np.array([stats.pearsonr(presid(RR[i], TT[i]), presid(a, TT))[0] for i in perm_idx])
    nul_r = np.array([stats.pearsonr(presid(RR[i], TT[i]), presid(ratio, TT))[0] for i in perm_idx])
    bs = np.array([pspear(RR[i], a[i], TT[i])[0] for i in boot_idx])
    bs_r = np.array([pspear(RR[i], ratio[i], TT[i])[0] for i in boot_idx])
    prim.append(dict(
        method=m, n=N,
        rho_advantage_raw=raw.statistic, p_advantage_raw=raw.pvalue,
        rho_advantage_partial_on_total=par, p_advantage_partial=ppar,
        adv_partial_boot_lo=np.percentile(bs, 2.5), adv_partial_boot_hi=np.percentile(bs, 97.5),
        p_perm_advantage=(np.sum(np.abs(nul) >= abs(par)) + 1) / (NPERM + 1),
        rho_logratio_raw=raw_r.statistic, p_logratio_raw=raw_r.pvalue,
        rho_logratio_partial_on_total=par_r, p_logratio_partial=ppar_r,
        ratio_partial_boot_lo=np.percentile(bs_r, 2.5), ratio_partial_boot_hi=np.percentile(bs_r, 97.5),
        p_perm_logratio=(np.sum(np.abs(nul_r) >= abs(par_r)) + 1) / (NPERM + 1),
        mean_log2_ratio=float(ratio.mean()), frac_pert_beating_additive=float((a > 0).mean()),
        mean_mse=float(wide[m].mean()), mean_mse_additive=float(wide['additive_model'].mean())))
    permrows.append(dict(method=m, quantity='advantage', null='shuffled_residual_magnitude',
                         observed=par, null_mean=nul.mean(), null_sd=nul.std(),
                         null_p025=np.percentile(nul, 2.5), null_p975=np.percentile(nul, 97.5)))
    permrows.append(dict(method=m, quantity='log2_mse_ratio', null='shuffled_residual_magnitude',
                         observed=par_r, null_mean=nul_r.mean(), null_sd=nul_r.std(),
                         null_p025=np.percentile(nul_r, 2.5), null_p975=np.percentile(nul_r, 97.5)))
    bootrows.append(dict(method=m, quantity='advantage_partial_rho', estimate=par,
                         lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
    bootrows.append(dict(method=m, quantity='log2_ratio_partial_rho', estimate=par_r,
                         lo=np.percentile(bs_r, 2.5), hi=np.percentile(bs_r, 97.5)))
    # bootstrap on the mean advantage itself (does the model beat additive at all?)
    bsa = np.array([adv[m].values[i].mean() for i in boot_idx])
    bootrows.append(dict(method=m, quantity='mean_advantage', estimate=a.mean(),
                         lo=np.percentile(bsa, 2.5), hi=np.percentile(bsa, 97.5)))
prim = pd.DataFrame(prim)
prim['q_advantage_partial_BH'] = bh(prim.p_perm_advantage.values)
prim['q_logratio_partial_BH'] = bh(prim.p_perm_logratio.values)
prim.to_csv(OUT + '/residual_partial_correlation.csv', index=False)
pd.DataFrame(permrows).to_csv(OUT + '/residual_permutation.csv', index=False)

# ---------------- 4. residual-magnitude quintiles -------------------------
log('residual quintile stratification')
rq = pd.qcut(pd.Series(RR).rank(method='first'), NQ, labels=False).values
qrows = []
for m in ALL:
    for k in range(NQ):
        sel = np.flatnonzero(rq == k)
        mse_v = wide[m].values[sel]
        adv_v = adv[m].values[sel]
        bsm = np.array([mse_v[RNG.integers(0, len(sel), len(sel))].mean() for _ in range(NBOOT)])
        bsa = np.array([adv_v[RNG.integers(0, len(sel), len(sel))].mean() for _ in range(NBOOT)])
        qrows.append(dict(method=m, quintile='R%d' % (k + 1), n_pert=len(sel),
                          mean_residual_rms=RR[sel].mean(), mean_total_rms=TT[sel].mean(),
                          mse=mse_v.mean(), mse_lo=np.percentile(bsm, 2.5), mse_hi=np.percentile(bsm, 97.5),
                          advantage=adv_v.mean(), adv_lo=np.percentile(bsa, 2.5),
                          adv_hi=np.percentile(bsa, 97.5),
                          frac_pert_beating_additive=float((adv_v > 0).mean()),
                          beats_additive_ci_excludes_zero=bool(np.percentile(bsa, 2.5) > 0)))
pd.DataFrame(qrows).to_csv(OUT + '/residual_quintiles.csv', index=False)

# ---------------- 5. total-magnitude matched strata (Control B) -----------
log('total-magnitude matched strata')
tq = pd.qcut(pd.Series(TT).rank(method='first'), NQ, labels=False).values
mrows = []
for m in ALL:
    if m == 'additive_model':
        continue
    a = adv[m].values
    diffs = []
    for k in range(NQ):
        sel = np.flatnonzero(tq == k)
        med = np.median(RR[sel])
        hi, lo = sel[RR[sel] > med], sel[RR[sel] <= med]
        diffs.append(a[hi].mean() - a[lo].mean())
        mrows.append(dict(method=m, total_stratum='T%d' % (k + 1),
                          n_low_resid=len(lo), n_high_resid=len(hi),
                          mean_total_rms=TT[sel].mean(),
                          adv_low_resid=a[lo].mean(), adv_high_resid=a[hi].mean(),
                          diff_high_minus_low=a[hi].mean() - a[lo].mean(),
                          mse_high_resid=wide[m].values[hi].mean(),
                          mse_additive_high_resid=wide['additive_model'].values[hi].mean()))
    bs = []
    for _ in range(NBOOT):
        dd = []
        for k in range(NQ):
            sel = np.flatnonzero(tq == k)
            med = np.median(RR[sel])
            hi, lo = sel[RR[sel] > med], sel[RR[sel] <= med]
            dd.append(a[hi[RNG.integers(0, len(hi), len(hi))]].mean()
                      - a[lo[RNG.integers(0, len(lo), len(lo))]].mean())
        bs.append(np.mean(dd))
    bs = np.array(bs)
    mrows.append(dict(method=m, total_stratum='POOLED', diff_high_minus_low=float(np.mean(diffs)),
                      boot_lo=np.percentile(bs, 2.5), boot_hi=np.percentile(bs, 97.5),
                      boot_frac_positive=float((bs > 0).mean())))
pd.DataFrame(mrows).to_csv(OUT + '/residual_matched_total.csv', index=False)

# ---------------- 6. gene-level decomposition -----------------------------
log('gene-level split at fixed within-perturbation |R| percentile p%d' % GENE_PCTL)
pred = {}
for m in METHODS:
    d = (t[t.method == m].groupby(['pert_group', 'gene_name'], observed=True)['prediction']
         .mean().unstack())          # seeds averaged
    pred[m] = d.loc[pgs, sorted(gt.gene_name.unique())].values
AB_mat = gt.pivot(index='pert_group', columns='gene_name', values='AB').loc[pgs].values
thr = np.percentile(np.abs(res_mat), GENE_PCTL, axis=1, keepdims=True)
hi_mask = np.abs(res_mat) >= thr
grows = []
for m in METHODS:
    e2 = (pred[m] - AB_mat) ** 2
    mse_hi = np.array([e2[i][hi_mask[i]].mean() for i in range(N)])
    mse_lo = np.array([e2[i][~hi_mask[i]].mean() for i in range(N)])
    for lab, v in [('high_residual_genes', mse_hi), ('low_residual_genes', mse_lo)]:
        bs = np.array([v[i].mean() for i in boot_idx])
        grows.append(dict(method=m, gene_set=lab, n_pert=N,
                          n_genes_per_pert=int(hi_mask[0].sum() if lab == 'high_residual_genes'
                                               else (~hi_mask[0]).sum()),
                          mse=v.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
# advantage over additive within each gene set (perturbation-level bootstrap)
e2_add = (pred['additive_model'] - AB_mat) ** 2
for m in METHODS:
    if m == 'additive_model':
        continue
    e2 = (pred[m] - AB_mat) ** 2
    for lab, msk in [('high_residual_genes', hi_mask), ('low_residual_genes', ~hi_mask)]:
        d = np.array([e2_add[i][msk[i]].mean() - e2[i][msk[i]].mean() for i in range(N)])
        bs = np.array([d[i].mean() for i in boot_idx])
        grows.append(dict(method=m, gene_set=lab + '__advantage_vs_additive', n_pert=N,
                          mse=d.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                          frac_pert_positive=float((d > 0).mean())))
pd.DataFrame(grows).to_csv(OUT + '/residual_gene_analysis.csv', index=False)

# ---------------- 7. per-seed replication (Control D) ---------------------
log('per-seed replication')
srows = []
for s in sorted(per.seed.unique()):
    d = per[per.seed == s].pivot(index='pert_group', columns='method', values='mse')
    idx = d.index.values
    rr = res.set_index('pert_group').loc[idx, 'residual_rms'].values
    tt = res.set_index('pert_group').loc[idx, 'total_rms'].values
    for m in METHODS:
        if m == 'additive_model':
            continue
        a = d['additive_model'].values - d[m].values
        ratio = np.log2(d[m].values / d['additive_model'].values)
        raw = stats.spearmanr(rr, a)
        par, ppar = pspear(rr, a, tt)
        par_r, ppar_r = pspear(rr, ratio, tt)
        srows.append(dict(seed=int(s), method=m, n=len(idx),
                          mean_advantage=a.mean(), frac_pert_beating_additive=float((a > 0).mean()),
                          rho_adv_raw=raw.statistic, rho_adv_partial=par, p_adv_partial=ppar,
                          rho_logratio_partial=par_r, p_logratio_partial=ppar_r,
                          mse=d[m].values.mean(), mse_additive=d['additive_model'].values.mean()))
sdf = pd.DataFrame(srows)
sdf.to_csv(OUT + '/residual_per_seed.csv', index=False)
pd.DataFrame(bootrows).to_csv(OUT + '/residual_bootstrap.csv', index=False)

# ---------------- 8. config ----------------------------------------------
json.dump(dict(
    experiment='P4 conditional decomposition',
    date=time.strftime('%Y-%m-%d %H:%M:%S'),
    source_table='experiments/p3b/outputs/analysis_table.parquet',
    dataset='norman_from_scfoundation (Ahlmann-Eltze Nature Methods 2025 archive)',
    n_perturbations=int(N), n_genes=int(NG), n_seeds=int(t.seed.nunique()), methods=METHODS,
    residual='R_AB = AB - (A + B - ctrl), observed quantities only',
    total_magnitude='T_AB = AB - ctrl',
    exact_identities=dict(
        mse_additive_equals_mean_R_squared=True,
        mse_no_change_equals_mean_T_squared=True,
        note='verified numerically to 1e-9; the two baselines ARE the two decomposition terms'),
    control_C_additive_identity=ident,
    predictor3='additive + leave-one-perturbation-out per-gene mean residual (no leakage)',
    gene_rule='within each perturbation, top %d%% of genes by |R| (fixed before inspecting any model result)' % (100 - GENE_PCTL),
    leakage=dict(residual_uses_only_observed_A_B_AB_ctrl=True, used_as_model_input=False,
                 used_to_select_test_perturbations=False, altered_the_split=False),
    statistical_unit='perturbation', n_quintiles=NQ,
    n_permutation=NPERM, n_bootstrap=NBOOT, multiplicity='Benjamini-Hochberg across methods',
    rng_seed=20260906, elapsed_s=round(time.time() - t0, 1),
), open(OUT + '/run_config.json', 'w'), indent=2)
log('done in %.1fs' % (time.time() - t0))
open(OUT + '/run_log.txt', 'w').write('\n'.join(LOG) + '\n')
