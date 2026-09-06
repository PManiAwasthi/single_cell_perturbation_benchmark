"""P3-A* breadth figures."""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

O = 'experiments/p3a_breadth/outputs/'
F = 'experiments/p3a_breadth/figures/'
os.makedirs(F, exist_ok=True)
plt.rcParams.update({'figure.dpi': 140, 'font.size': 9, 'axes.grid': True, 'grid.alpha': .25,
                     'axes.spines.top': False, 'axes.spines.right': False})

meta = pd.read_csv(O + 'perturbation_breadth.csv')
prim = pd.read_csv(O + 'breadth_primary.csv')
cv = pd.read_csv(O + 'breadth_cv_comparison.csv')
mm = pd.read_csv(O + 'breadth_matched_magnitude.csv')
sd = pd.read_csv(O + 'breadth_per_seed.csv')
perm = pd.read_csv(O + 'breadth_permutation.csv')

DEEP = ['geneformer', 'gears', 'scgpt', 'scfoundation', 'scbert', 'uce', 'cpa']
ORDER = DEEP + ['additive_model']
OUTC = ['advantage_vs_no_change', 'advantage_vs_additive_model']
TIT = {'advantage_vs_no_change': 'advantage over no_change',
       'advantage_vs_additive_model': 'advantage over additive_model', 'mse': 'MSE'}

# ---- fig1 breadth vs magnitude ------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.3))
ax[0].hist(meta.breadth, bins=25, color='#4878a8', edgecolor='w')
ax[0].set(xlabel='breadth = frac. genes responding in both guides', ylabel='n perturbations',
          title='Breadth distribution (n=%d)\n%d-%d of 1000 genes' %
                (len(meta), meta.n_genes_responding.min(), meta.n_genes_responding.max()))
r = stats.spearmanr(meta.breadth, meta.magnitude)
ax[1].scatter(meta.magnitude, meta.breadth, s=15, c='#c05a3c')
ax[1].set(xlabel='magnitude RMS(A+B-2ctrl)', ylabel='breadth',
          title='Breadth is largely independent\nof magnitude: rho=%.3f' % r.statistic)
r2 = stats.spearmanr(meta.breadth, meta.eff_mean)
ax[2].scatter(meta.eff_mean, meta.breadth, s=15, c='#6a8a5a')
ax[2].set(xlabel='eff_mean (stricter magnitude control)', ylabel='breadth',
          title='vs stricter control: rho=%.3f' % r2.statistic)
fig.tight_layout(); fig.savefig(F + 'fig1_breadth_vs_magnitude.png'); plt.close(fig)

# ---- fig2 breadth vs model advantage (quintile view, post-hoc) ----------
q = pd.qcut(meta.breadth.rank(method='first'), 5, labels=['B1', 'B2', 'B3', 'B4', 'B5'])
meta2 = meta.assign(bq=q)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
adv_src = pd.read_csv('experiments/p3a/outputs/model_vs_baseline.csv').set_index('pert_group')
adv_src = adv_src.loc[meta.pert_group]
for j, base in enumerate(['no_change', 'additive_model']):
    for m in ORDER:
        col = '%s__vs__%s' % (m, base)
        if col not in adv_src.columns or m == base:
            continue
        v = pd.Series(adv_src[col].values, index=meta2.bq.values).groupby(level=0).mean()
        if m == 'cpa':
            continue
        ax[j].plot(range(5), v.loc[['B1', 'B2', 'B3', 'B4', 'B5']].values, 'o-', ms=4, label=m)
    ax[j].axhline(0, color='k', lw=.9)
    ax[j].set(xticks=range(5), xticklabels=['B1', 'B2', 'B3', 'B4', 'B5'],
              xlabel='breadth quintile (low -> high)', ylabel='MSE(%s) - MSE(model)' % base,
              title='Advantage over %s by breadth\n(visualisation only; primary test is continuous)' % base)
    ax[j].legend(fontsize=6.5, ncol=2)
fig.tight_layout(); fig.savefig(F + 'fig2_breadth_vs_model_advantage.png'); plt.close(fig)

# ---- fig3 partial breadth effect ----------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for j, oc in enumerate(OUTC):
    d = prim[prim.outcome == oc].set_index('method')
    ms = [m for m in ORDER + ['no_change'] if m in d.index]
    y = np.arange(len(ms))
    d = d.loc[ms]
    ax[j].barh(y - .18, d.rho_breadth_raw, .36, color='#a8c4dc', label='raw rho')
    ax[j].barh(y + .18, d.rho_breadth_partial_on_magnitude, .36, color='#2f5f8f',
               xerr=[d.rho_breadth_partial_on_magnitude - d.boot_lo,
                     d.boot_hi - d.rho_breadth_partial_on_magnitude],
               error_kw=dict(lw=.9, capsize=2), label='partial | magnitude (95% boot CI)')
    nul = perm[(perm.outcome == oc) & (perm.null == 'within_magnitude_shuffle')].set_index('method').loc[ms]
    ax[j].fill_betweenx([-.6, len(ms) - .4], nul.null_p025.mean(), nul.null_p975.mean(),
                        color='#cccccc', alpha=.5, zorder=0, label='within-magnitude null 95%')
    ax[j].axvline(0, color='k', lw=.9)
    ax[j].set(yticks=y, yticklabels=ms, ylim=(-.7, len(ms) - .3),
              xlabel='Spearman rho with %s' % TIT[oc], title=TIT[oc])
    for i, (v, qv) in enumerate(zip(d.rho_breadth_partial_on_magnitude, d.q_perm_within_magnitude_BH)):
        ax[j].text(v + (.02 if v >= 0 else -.02), i + .18, 'q=%.3f' % qv, fontsize=6,
                   va='center', ha='left' if v >= 0 else 'right')
ax[0].legend(fontsize=7, loc='upper left', framealpha=.9)
fig.suptitle('Breadth effect before and after controlling for response magnitude', fontsize=10)
fig.tight_layout(); fig.savefig(F + 'fig3_partial_breadth_effect.png'); plt.close(fig)

# ---- fig4 matched magnitude ---------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
for j, oc in enumerate(OUTC):
    d = mm[(mm.outcome == oc) & (mm.magnitude_stratum == 'POOLED')].set_index('method')
    ms = [m for m in ORDER if m in d.index]
    d = d.loc[ms]
    y = np.arange(len(ms))
    ax[j].barh(y, d.diff_high_minus_low, .6, color='#4878a8',
               xerr=[d.diff_high_minus_low - d.boot_lo, d.boot_hi - d.diff_high_minus_low],
               error_kw=dict(lw=.9, capsize=2))
    ax[j].axvline(0, color='k', lw=.9)
    ax[j].set(yticks=y, yticklabels=ms, xlabel='high-breadth minus low-breadth',
              title='Matched magnitude: %s\n(split at median breadth within each\nmagnitude quintile, pooled)' % TIT[oc])
d = mm[(mm.outcome == 'advantage_vs_no_change') & (mm.magnitude_stratum != 'POOLED')]
for m in ['geneformer', 'gears', 'scgpt', 'scfoundation', 'scbert']:
    x = d[d.method == m]
    ax[2].plot(range(len(x)), x.diff_high_minus_low, 'o-', ms=4, label=m)
ax[2].axhline(0, color='k', lw=.9)
ax[2].set(xticks=range(5), xticklabels=['M1', 'M2', 'M3', 'M4', 'M5'],
          xlabel='magnitude stratum', ylabel='high - low breadth advantage',
          title='Per magnitude stratum\n(advantage vs no_change)')
ax[2].legend(fontsize=6.5)
fig.tight_layout(); fig.savefig(F + 'fig4_matched_magnitude.png'); plt.close(fig)

# ---- fig5 cross-validated gain ------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
for j, oc in enumerate(OUTC + ['mse']):
    d = cv[cv.outcome == oc].set_index('method')
    ms = [m for m in ORDER if m in d.index]
    d = d.loc[ms]
    y = np.arange(len(ms))
    ax[j].barh(y, d.delta_r2, .6, color='#6a8a5a',
               xerr=[d.delta_r2 - d.delta_r2_boot_lo, d.delta_r2_boot_hi - d.delta_r2],
               error_kw=dict(lw=.9, capsize=2))
    ax[j].axvline(0, color='k', lw=.9)
    ax[j].set(yticks=y, yticklabels=ms, xlabel='CV R2 gain from adding breadth',
              title='%s\nmagnitude+breadth vs magnitude only' % TIT[oc])
    for i, (g, r0) in enumerate(zip(d.delta_r2, d.r2_magnitude)):
        ax[j].text(g, i, '  R2 %.2f->%.2f' % (r0, r0 + g), fontsize=6, va='center')
fig.tight_layout(); fig.savefig(F + 'fig5_crossvalidated_gain.png'); plt.close(fig)

# ---- fig6 per-seed replication ------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for j, oc in enumerate(OUTC):
    d = sd[sd.outcome == oc]
    ms = [m for m in ORDER if m in d.method.values]
    for i, m in enumerate(ms):
        x = d[d.method == m]
        ax[j].scatter(x.rho_partial, [i] * len(x), s=26,
                      c=['#2f5f8f' if p < .05 else '#b8c8d8' for p in x.p_partial], zorder=3)
        ax[j].plot([x.rho_partial.min(), x.rho_partial.max()], [i, i], color='#888', lw=1, zorder=2)
        ax[j].scatter([x.rho_partial.mean()], [i], marker='|', s=260, c='k', zorder=4)
    ax[j].axvline(0, color='k', lw=.9)
    ax[j].set(yticks=range(len(ms)), yticklabels=ms,
              xlabel='partial rho (breadth | magnitude), per seed',
              title='%s\n5 seeds; dark = p<0.05; bar = mean' % TIT[oc])
fig.tight_layout(); fig.savefig(F + 'fig6_per_seed_replication.png'); plt.close(fig)
print('figures written to', F)
