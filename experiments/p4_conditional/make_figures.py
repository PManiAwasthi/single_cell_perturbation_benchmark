"""P4 figures."""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

O = 'experiments/p4_conditional/outputs/'
F = 'experiments/p4_conditional/figures/'
os.makedirs(F, exist_ok=True)
plt.rcParams.update({'figure.dpi': 140, 'font.size': 9, 'axes.grid': True, 'grid.alpha': .25,
                     'axes.spines.top': False, 'axes.spines.right': False})

res = pd.read_csv(O + 'residual_summary.csv')
q = pd.read_csv(O + 'residual_quintiles.csv')
prim = pd.read_csv(O + 'residual_partial_correlation.csv')
mm = pd.read_csv(O + 'residual_matched_total.csv')
gene = pd.read_csv(O + 'residual_gene_analysis.csv')
sd = pd.read_csv(O + 'residual_per_seed.csv')
boot = pd.read_csv(O + 'residual_bootstrap.csv')

DEEP = ['geneformer', 'gears', 'scgpt', 'scfoundation', 'scbert', 'uce', 'cpa']
ORDER = ['additive_plus_loo_residual', 'geneformer', 'gears', 'scbert', 'uce', 'scgpt',
         'scfoundation', 'no_change', 'cpa']
Q = ['R%d' % (i + 1) for i in range(5)]
C = dict(zip(ORDER, plt.cm.tab10(np.linspace(0, 1, 10))[:9]))
C['additive_plus_loo_residual'] = '#2f7f4f'

# ---- fig1 residual distribution -----------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(12, 3.3))
ax[0].hist(res.residual_rms, bins=25, color='#4878a8', edgecolor='w')
ax[0].set(xlabel='RMS(R) residual magnitude', ylabel='n perturbations',
          title='Non-additive residual (n=%d)\nmedian %.4f' % (len(res), res.residual_rms.median()))
ax[1].hist(res.residual_fraction, bins=25, color='#c05a3c', edgecolor='w')
ax[1].axvline(res.residual_fraction.median(), color='k', ls='--', lw=1)
ax[1].axvline(1.0, color='#666', ls=':', lw=1)
ax[1].set(xlabel='RMS(R) / RMS(AB-ctrl)', ylabel='n perturbations',
          title='Residual as a fraction of total response\nmedian %.3f (dotted = residual equals total)'
                % res.residual_fraction.median())
ax[2].hist(res.residual_mae, bins=25, color='#6a8a5a', edgecolor='w')
ax[2].set(xlabel='MAE(R)', ylabel='n perturbations', title='Residual MAE\nmedian %.4f' % res.residual_mae.median())
fig.tight_layout(); fig.savefig(F + 'fig1_residual_distribution.png'); plt.close(fig)

# ---- fig2 residual vs total magnitude ------------------------------------
rvm = pd.read_csv(O + 'residual_vs_magnitude.csv').iloc[0]
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
ax[0].scatter(res.total_rms, res.residual_rms, s=16, c='#4878a8')
lim = [0, res.total_rms.max() * 1.05]
ax[0].plot(lim, lim, 'k--', lw=.7, label='R = total')
ax[0].set(xlabel='total magnitude RMS(AB-ctrl)', ylabel='residual magnitude RMS(R)', xlim=lim,
          title='Spearman %.3f [%.3f, %.3f]\nperm p=%.4f' %
                (rvm.spearman, rvm.boot_lo, rvm.boot_hi, rvm.p_permutation))
ax[0].legend(fontsize=7)
ax[1].scatter(res.total_rms, res.residual_fraction, s=16, c='#c05a3c')
ax[1].axhline(1, color='#666', ls=':', lw=1)
ax[1].set(xlabel='total magnitude RMS(AB-ctrl)', ylabel='residual fraction',
          title='Residual fraction vs total magnitude\nSpearman %.3f' % rvm.spearman_fraction_vs_total)
fig.tight_layout(); fig.savefig(F + 'fig2_residual_vs_total_magnitude.png'); plt.close(fig)

# ---- fig3 advantage vs residual (partial rho + the mechanical caveat) ----
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
d = prim.set_index('method')
ms = [m for m in ORDER if m in d.index]
d = d.loc[ms]
y = np.arange(len(ms))
ax[0].barh(y, d.rho_advantage_partial_on_total, .6,
           color=[C[m] for m in ms],
           xerr=[d.rho_advantage_partial_on_total - d.adv_partial_boot_lo,
                 d.adv_partial_boot_hi - d.rho_advantage_partial_on_total],
           error_kw=dict(lw=.9, capsize=2))
ax[0].axvline(0, color='k', lw=.9)
ax[0].set(yticks=y, yticklabels=ms, xlabel='partial rho (advantage vs RMS(R) | total magnitude)',
          title='Advantage rises with residual for every method\nBUT this is partly mechanical:'
                '\nMSE(additive) == mean(R^2) exactly')
mad = pd.read_csv(O + 'model_error_vs_residual.csv')
mad = mad[mad.method != 'additive_model (identity)'].set_index('method')
ms2 = [m for m in ORDER + ['additive_model'] if m in mad.index]
mad = mad.loc[ms2]
y2 = np.arange(len(ms2))
ax[1].barh(y2, mad.rho_mse_vs_residual_partial_on_total, .6, color=[C.get(m, '#888') for m in ms2])
ax[1].axvline(0, color='k', lw=.9)
ax[1].axvline(1, color='#b04a8a', lw=1, ls='--')
ax[1].text(1.0, len(ms2) - .5, ' additive = 1.0\n by identity', fontsize=6.5, color='#b04a8a', va='top')
ax[1].set(yticks=y2, yticklabels=ms2, xlabel="partial rho (model's own MSE vs RMS(R) | total)",
          title="Diagnostic: does each model's OWN error track\nthe residual? (cannot distinguish"
                "\n'captures it' from 'error dominated by misfit')")
fig.tight_layout(); fig.savefig(F + 'fig3_model_advantage_vs_residual.png'); plt.close(fig)

# ---- fig4 residual quintiles: THE CROSSING TEST -------------------------
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for m in ORDER:
    if m == 'cpa':
        continue
    dd = q[q.method == m].set_index('quintile').loc[Q]
    ax[0].plot(range(5), dd.mse, 'o-', ms=4, color=C[m], label=m)
dd = q[q.method == 'additive_model'].set_index('quintile').loc[Q]
ax[0].plot(range(5), dd.mse, 'ks--', ms=5, lw=2, label='additive_model')
ax[0].set(xticks=range(5), xticklabels=Q, xlabel='residual-magnitude quintile', ylabel='MSE',
          yscale='log', title='MSE by residual quintile\n(cpa omitted, off scale at 0.11-0.19)')
ax[0].legend(fontsize=6.5, ncol=2)
for m in ORDER:
    if m == 'cpa':
        continue
    dd = q[q.method == m].set_index('quintile').loc[Q]
    ax[1].plot(range(5), dd.advantage, 'o-', ms=4, color=C[m], label=m)
    ax[1].fill_between(range(5), dd.adv_lo, dd.adv_hi, color=C[m], alpha=.15)
ax[1].axhline(0, color='k', lw=1.2)
ax[1].set(xticks=range(5), xticklabels=Q, xlabel='residual-magnitude quintile',
          ylabel='MSE(additive) - MSE(model)',
          title='THE CROSSING TEST: does any model rise above zero?\n'
                'Only additive+LOO-residual does (R5, CI excludes 0)')
ax[1].legend(fontsize=6.5, ncol=2)
fig.tight_layout(); fig.savefig(F + 'fig4_residual_quintiles.png'); plt.close(fig)

# ---- fig5 high-residual comparison: gene level + matched total ----------
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4))
gg = gene[~gene.gene_set.str.contains('advantage')].pivot(index='method', columns='gene_set', values='mse')
ms3 = [m for m in ORDER + ['additive_model'] if m in gg.index and m != 'cpa']
gg = gg.loc[ms3]
y3 = np.arange(len(ms3))
ax[0].barh(y3 - .2, gg.high_residual_genes, .4, color='#c05a3c', label='top 20% |R| genes')
ax[0].barh(y3 + .2, gg.low_residual_genes, .4, color='#a8c4dc', label='bottom 80%')
ax[0].set(yticks=y3, yticklabels=ms3, xlabel='MSE', title='Gene-level error split\n(fixed within-perturbation p80 rule)')
ax[0].legend(fontsize=7)
ga = gene[gene.gene_set == 'high_residual_genes__advantage_vs_additive'].set_index('method')
ms4 = [m for m in ORDER if m in ga.index and m != 'cpa']
ga = ga.loc[ms4]
y4 = np.arange(len(ms4))
ax[1].barh(y4, ga.mse, .6, color=['#2f7f4f' if l > 0 else '#8898a8' for l in ga.lo],
           xerr=[ga.mse - ga.lo, ga.hi - ga.mse], error_kw=dict(lw=.9, capsize=2))
ax[1].axvline(0, color='k', lw=.9)
ax[1].set(yticks=y4, yticklabels=ms4, xlabel='MSE(additive) - MSE(model), high-|R| genes',
          title='On the genes where additivity fails:\ngeneformer beats additive (CI excludes 0)')
pm = mm[mm.total_stratum == 'POOLED'].set_index('method')
ms5 = [m for m in ORDER if m in pm.index and m != 'cpa']
pm = pm.loc[ms5]
y5 = np.arange(len(ms5))
ax[2].barh(y5, pm.diff_high_minus_low, .6,
           color=['#2f7f4f' if l > 0 else '#8898a8' for l in pm.boot_lo],
           xerr=[pm.diff_high_minus_low - pm.boot_lo, pm.boot_hi - pm.diff_high_minus_low],
           error_kw=dict(lw=.9, capsize=2))
ax[2].axvline(0, color='k', lw=.9)
ax[2].set(yticks=y5, yticklabels=ms5, xlabel='high-residual minus low-residual advantage',
          title='Control B: matched total magnitude\n(residual effect survives the control)')
fig.tight_layout(); fig.savefig(F + 'fig5_high_residual_model_comparison.png'); plt.close(fig)

# ---- fig6 per-seed replication -------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
ms6 = [m for m in ORDER if m in sd.method.values and m != 'additive_plus_loo_residual']
for i, m in enumerate(ms6):
    x = sd[sd.method == m]
    ax[0].scatter(x.rho_adv_partial, [i] * len(x), s=26,
                  c=['#2f5f8f' if p < .05 else '#b8c8d8' for p in x.p_adv_partial], zorder=3)
    ax[0].plot([x.rho_adv_partial.min(), x.rho_adv_partial.max()], [i, i], color='#888', lw=1)
    ax[1].scatter(x.mean_advantage, [i] * len(x), s=26, c='#c05a3c', zorder=3)
    ax[1].plot([x.mean_advantage.min(), x.mean_advantage.max()], [i, i], color='#888', lw=1)
ax[0].axvline(0, color='k', lw=.9)
ax[0].set(yticks=range(len(ms6)), yticklabels=ms6, xlabel='partial rho (advantage vs RMS(R) | total)',
          title='Per-seed: residual association\n(dark = p<0.05)')
ax[1].axvline(0, color='k', lw=1.2)
ax[1].set(xlabel='mean advantage over additive', xlim=(-0.035, 0.01),
          title='Per-seed: mean advantage over additive\n0/5 seeds positive for every deep model'
                '\n(cpa off scale at -0.14)')
fig.tight_layout(); fig.savefig(F + 'fig6_per_seed_replication.png'); plt.close(fig)
print('figures written to', F)
