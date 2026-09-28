"""Phase B - metric robustness on the EXISTING prediction archive.

Implements exactly PAPER1/phaseB_prereg.md. No new predictions, models, data or thresholds.
Primary endpoint remains MSE; the other five are reported alongside it, not in place of it.
"""
import json, os, time
import numpy as np, pandas as pd
from scipy import stats

OUT = 'results/metric_robustness'
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(20260906)          # same seed as P4
NBOOT = 2000
LOG = []


def log(m):
    s = '[%s] %s' % (time.strftime('%H:%M:%S'), m)
    print(s, flush=True)
    LOG.append(s)


DEEP = ['geneformer', 'gears', 'scbert', 'uce', 'scfoundation', 'scgpt', 'cpa']
t0 = time.time()

log('loading archived predictions (unmodified)')
t = pd.read_parquet('experiments/p3b/outputs/analysis_table.parquet',
                    columns=['seed', 'method', 'pert_group', 'gene_name', 'prediction',
                             'AB', 'A', 'B', 'ctrl', 'add'])
METHODS = sorted(t.method.unique())
log('rows=%d methods=%s' % (len(t), METHODS))

# ---------------- per (method, seed, perturbation) metrics ----------------
log('computing six metrics per (method, seed, perturbation)')
EPS = 1e-15


def metrics(d):
    p = d.prediction.values
    y = d.AB.values
    c = d.ctrl.values
    a = d['add'].values
    e2 = float(np.sum((p - y) ** 2))
    dp_c, do_c = p - c, y - c          # control-referenced deltas
    dp_a, do_a = p - a, y - a          # additive-referenced deltas (do_a == residual R)
    ss_c = float(np.sum(do_c ** 2))
    ss_a = float(np.sum(do_a ** 2))
    # Pearson is undefined when either delta vector is constant (degenerate baselines)
    pc = float(stats.pearsonr(dp_c, do_c).statistic) if dp_c.std() > 0 and do_c.std() > 0 else np.nan
    pa = float(stats.pearsonr(dp_a, do_a).statistic) if dp_a.std() > 0 and do_a.std() > 0 else np.nan
    return pd.Series(dict(
        mse=float(np.mean((p - y) ** 2)),
        mae=float(np.mean(np.abs(p - y))),
        pearson_dctrl=pc,
        r2_dctrl=1 - e2 / ss_c if ss_c > EPS else np.nan,
        pearson_dadd=pa,
        r2_dadd=1 - e2 / ss_a if ss_a > EPS else np.nan))


per = (t.sort_values(['method', 'seed', 'pert_group', 'gene_name'])
        .groupby(['method', 'seed', 'pert_group'], observed=True)
        .apply(metrics, include_groups=False).reset_index())
per.to_csv(OUT + '/metric_per_seed_pert.csv', index=False)
log('per (method,seed,pert) rows=%d' % len(per))

MET = ['mse', 'mae', 'pearson_dctrl', 'r2_dctrl', 'pearson_dadd', 'r2_dadd']
LOWER_BETTER = {'mse', 'mae'}

# perturbation is the unit: average seeds within perturbation
pp = per.groupby(['method', 'pert_group'], observed=True)[MET].mean().reset_index()
wide = {m: pp.pivot(index='pert_group', columns='method', values=m) for m in MET}
PGS = wide['mse'].index.values
N = len(PGS)
log('n perturbations = %d' % N)

# degeneracy audit
deg = []
for m in METHODS:
    for k in MET:
        v = wide[k][m]
        deg.append(dict(method=m, metric=k, n_nan=int(v.isna().sum()),
                        n_total=int(len(v)), all_nan=bool(v.isna().all()),
                        constant=bool(v.nunique(dropna=True) <= 1)))
pd.DataFrame(deg).to_csv(OUT + '/metric_degeneracy_audit.csv', index=False)

# ---------------- A. metric comparison + D. confidence intervals ---------
log('bootstrap over perturbations (%d resamples)' % NBOOT)
boot_idx = [RNG.integers(0, N, N) for _ in range(NBOOT)]
rows = []
for k in MET:
    W = wide[k]
    base = W['additive_model'].values
    for m in METHODS:
        v = W[m].values
        ok = np.isfinite(v)
        est = float(np.nanmean(v))
        # advantage oriented so positive = model better than additive
        d = (base - v) if k in LOWER_BETTER else (v - base)
        okd = np.isfinite(d)
        adv = float(np.nanmean(d))
        bs = np.array([np.nanmean(d[i]) for i in boot_idx])
        lo, hi = np.percentile(bs, 2.5), np.percentile(bs, 97.5)
        rows.append(dict(
            metric=k, method=m,
            higher_is_better=k not in LOWER_BETTER,
            estimate=est, additive_estimate=float(np.nanmean(base)),
            advantage_vs_additive=adv if m != 'additive_model' else 0.0,
            ci_lo=lo if m != 'additive_model' else 0.0,
            ci_hi=hi if m != 'additive_model' else 0.0,
            ci_excludes_zero=bool((lo > 0 or hi < 0)) if m != 'additive_model' else False,
            favours_model=bool(lo > 0) if m != 'additive_model' else False,
            n_pert=int(okd.sum()), n_pert_defined=int(ok.sum()),
            degenerate=bool(not np.isfinite(est) or (np.isfinite(v).sum() == 0)),
            bootstrap_unit='perturbation', n_boot=NBOOT))
mc = pd.DataFrame(rows)
mc.to_csv(OUT + '/metric_comparison.csv', index=False)

# ---------------- B. residual-space table (metrics 5-6) ------------------
res_tbl = mc[mc.metric.isin(['pearson_dadd', 'r2_dadd'])].copy()
res_tbl.to_csv(OUT + '/residual_space_comparison.csv', index=False)

# ---------------- E. per-seed consistency -------------------------------
log('per-seed consistency')
seed_rows = []
for s in sorted(per.seed.unique()):
    d = per[per.seed == s]
    for k in MET:
        W = d.pivot(index='pert_group', columns='method', values=k)
        base = W['additive_model'].values
        for m in METHODS:
            if m == 'additive_model':
                continue
            v = W[m].values
            dd = (base - v) if k in LOWER_BETTER else (v - base)
            seed_rows.append(dict(seed=int(s), metric=k, method=m,
                                  advantage=float(np.nanmean(dd)),
                                  n_pert=int(np.isfinite(dd).sum())))
sd = pd.DataFrame(seed_rows)
sd.to_csv(OUT + '/metric_per_seed.csv', index=False)
cons = (sd.groupby(['metric', 'method'])
          .agg(mean_adv=('advantage', 'mean'), min_adv=('advantage', 'min'),
               max_adv=('advantage', 'max'),
               n_seeds_favouring_model=('advantage', lambda v: int((v > 0).sum())),
               n_seeds=('advantage', 'size')).reset_index())
cons.to_csv(OUT + '/metric_per_seed_consistency.csv', index=False)

# ---------------- C. Tier 3: |R|-stratified re-presentation --------------
log('Tier 3: re-presenting the existing |R| gene split (no re-derivation)')
gene = pd.read_csv('experiments/p4_conditional/outputs/residual_gene_analysis.csv')
ga = gene[gene.gene_set == 'high_residual_genes__advantage_vs_additive'].set_index('method')
gl = gene[gene.gene_set == 'low_residual_genes__advantage_vs_additive'].set_index('method')
gm = gene[~gene.gene_set.str.contains('advantage')].pivot(index='method', columns='gene_set',
                                                          values='mse')
eq = mc[(mc.metric == 'mse')].set_index('method')
w_rows = []
for m in [x for x in DEEP if x in ga.index]:
    hi, lo_ = ga.loc[m, 'mse'], gl.loc[m, 'mse']
    w_rows.append(dict(
        method=m,
        mse_high_R_genes=gm.loc[m, 'high_residual_genes'],
        mse_low_R_genes=gm.loc[m, 'low_residual_genes'],
        mse_high_R_additive=gm.loc['additive_model', 'high_residual_genes'],
        mse_low_R_additive=gm.loc['additive_model', 'low_residual_genes'],
        adv_high_R=hi, adv_high_R_lo=ga.loc[m, 'lo'], adv_high_R_hi=ga.loc[m, 'hi'],
        adv_low_R=lo_, adv_low_R_lo=gl.loc[m, 'lo'], adv_low_R_hi=gl.loc[m, 'hi'],
        weighted_contrib_high=hi * 0.2, weighted_contrib_low=lo_ * 0.8,
        equal_weighted_advantage=eq.loc[m, 'advantage_vs_additive'],
        equal_weighted_ci_lo=eq.loc[m, 'ci_lo'], equal_weighted_ci_hi=eq.loc[m, 'ci_hi'],
        sign_flips_with_weighting=bool((hi > 0) != (eq.loc[m, 'advantage_vs_additive'] > 0))))
wt = pd.DataFrame(w_rows)
wt.to_csv(OUT + '/residual_magnitude_weighting.csv', index=False)

# ---------------- branch assignment (mechanical, before interpretation) --
log('assigning pre-registered branch')
dm = mc[(mc.method.isin(DEEP)) & (~mc.degenerate)]
n_fav = int(dm.favours_model.sum())
fav_detail = dm[dm.favours_model][['metric', 'method', 'advantage_vs_additive', 'ci_lo', 'ci_hi']]
n_tests = int(len(dm))
by_metric = dm.groupby('metric').favours_model.sum().to_dict()
branch = ('A' if n_fav == 0 else
          'C' if n_fav > n_tests / 2 else 'B')
summary = dict(
    n_tests=n_tests, n_favouring_model=n_fav, favouring_by_metric=by_metric,
    branch=branch, n_perturbations=int(N), bootstrap='perturbation, %d resamples' % NBOOT,
    primary_endpoint='MSE (unchanged)',
    note='favours_model requires the 95% CI of advantage-vs-additive to lie strictly above zero')
json.dump(summary, open(OUT + '/metric_branch_assignment.json', 'w'), indent=2)
log('branch = %s (%d of %d deep-model tests favour the model)' % (branch, n_fav, n_tests))
if len(fav_detail):
    log('tests favouring a deep model:\n' + fav_detail.to_string(index=False))

json.dump(dict(
    phase='B - metric robustness', date=time.strftime('%Y-%m-%d %H:%M:%S'),
    spec='configs/phaseB_preregistration.md', source='experiments/p3b/outputs/analysis_table.parquet',
    predictions_modified=False, new_models=0, new_data=0, thresholds_tuned=0,
    metrics=MET, statistical_unit='perturbation', n_perturbations=int(N),
    n_bootstrap=NBOOT, rng_seed=20260906,
    identities_declared=['R2(dctrl) = 1 - MSE_model/MSE_no_change',
                         'R2(dadd)  = 1 - MSE_model/MSE_additive'],
    elapsed_s=round(time.time() - t0, 1)), open(OUT + '/phaseB_run_config.json', 'w'), indent=2)
open(OUT + '/phaseB_run_log.txt', 'w').write('\n'.join(LOG) + '\n')
log('done in %.1fs' % (time.time() - t0))
