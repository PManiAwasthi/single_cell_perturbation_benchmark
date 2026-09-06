"""PAPER 1 main figures. Composed from completed analysis outputs only -- no new analysis.

Locked conventions across every figure:
  model order   : Additive, Geneformer, GEARS, scBERT, UCE, scFoundation, scGPT, No-change, CPA
  advantage sign: positive = model better than the stated reference
  statistical unit: perturbation (n=122); error bars are 95% bootstrap CIs over perturbations
  grayscale-safe: every series carries a distinct marker and linestyle as well as a colour
"""
import os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from scipy import stats

P3B, P5, P3A, P3AS, P4 = ('experiments/p3b/outputs/', 'experiments/p5/outputs/',
                          'experiments/p3a/outputs/', 'experiments/p3a_breadth/outputs/',
                          'experiments/p4_conditional/outputs/')
F = 'PAPER1/figures/'
os.makedirs(F, exist_ok=True)
plt.rcParams.update({'figure.dpi': 200, 'font.size': 7.5, 'axes.grid': True, 'grid.alpha': .22,
                     'grid.linewidth': .5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': .7, 'xtick.major.width': .7, 'ytick.major.width': .7,
                     'legend.frameon': False, 'font.family': 'DejaVu Sans'})

# ---- locked naming / ordering -------------------------------------------
NAME = {'additive_model': 'Additive', 'no_change': 'No-change', 'geneformer': 'Geneformer',
        'gears': 'GEARS', 'scgpt': 'scGPT', 'scfoundation': 'scFoundation', 'scbert': 'scBERT',
        'uce': 'UCE', 'cpa': 'CPA', 'additive_plus_loo_residual': 'Additive + LOO residual'}
ORD = ['geneformer', 'gears', 'scbert', 'uce', 'scfoundation', 'scgpt', 'cpa']       # deep models
ORD_ALL = ['additive_model'] + ORD + ['no_change']
STY = {'geneformer': ('o', '-', '#1f4e79'), 'gears': ('s', '-', '#c0504d'),
       'scbert': ('^', '--', '#7f6000'), 'uce': ('v', ':', '#9b59b6'),
       'scfoundation': ('D', '-.', '#2e7d32'), 'scgpt': ('P', '--', '#d35400'),
       'cpa': ('X', ':', '#7f7f7f'), 'additive_model': ('*', '-', '#000000'),
       'no_change': ('h', '--', '#909090'),
       'additive_plus_loo_residual': ('d', '-', '#00695c')}


def styled(ax, m, x, y, **kw):
    mk, ls, c = STY[m]
    kw.setdefault('lw', 1.1)
    return ax.plot(x, y, marker=mk, ls=ls, color=c, ms=3.2, label=NAME[m], **kw)


def panel(ax, letter, dx=-0.16, dy=1.06):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=10, fontweight='bold', va='top')


# ---- shared data ---------------------------------------------------------
res = pd.read_csv(P4 + 'residual_summary.csv')
mv = pd.read_csv(P4 + 'model_vs_additive.csv')
q4 = pd.read_csv(P4 + 'residual_quintiles.csv')
bt4 = pd.read_csv(P4 + 'residual_bootstrap.csv')
gene4 = pd.read_csv(P4 + 'residual_gene_analysis.csv')
sd4 = pd.read_csv(P4 + 'residual_per_seed.csv')
mm4 = pd.read_csv(P4 + 'residual_matched_total.csv')
N = len(res)
Q = ['R%d' % (i + 1) for i in range(5)]

# =========================================================================
# FIGURE 1 - evaluation framework and structural decomposition
# =========================================================================
fig = plt.figure(figsize=(7.2, 4.6))
gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.0], hspace=.52, wspace=.36)

# A: schematic
ax = fig.add_subplot(gs[0, :2]); ax.axis('off'); panel(ax, 'a', dx=-.03, dy=1.02)
ax.set_xlim(0, 10); ax.set_ylim(0, 4.2)
lv = {'ctrl': 0.55, 'A': 1.5, 'B': 1.15, 'add': 2.1, 'AB': 2.95}
xs = {'ctrl': 0.7, 'A': 2.1, 'B': 3.1, 'add': 5.0, 'AB': 7.2}
for k, lab, col in [('ctrl', r'$Y_{ctrl}$', '#999999'), ('A', r'$Y_A$', '#4878a8'),
                    ('B', r'$Y_B$', '#4878a8'), ('add', r'$Y_A+Y_B-Y_{ctrl}$', '#000000'),
                    ('AB', r'$Y_{AB}$', '#c0504d')]:
    ax.add_patch(Rectangle((xs[k] - .38, 0), .76, lv[k], fc=col, ec='none',
                           alpha=.35 if k != 'add' else .18))
    ax.plot([xs[k] - .38, xs[k] + .38], [lv[k]] * 2, color=col, lw=1.6)
    ax.text(xs[k], -.28, lab, ha='center', fontsize=7)
ax.plot([xs['add'] - .38, xs['AB'] + .38], [lv['add']] * 2, color='k', lw=.7, ls='--')
ax.annotate('', xy=(xs['AB'] + .62, lv['AB']), xytext=(xs['AB'] + .62, lv['add']),
            arrowprops=dict(arrowstyle='<->', lw=1.3, color='#c0504d'))
ax.text(xs['AB'] + .78, (lv['AB'] + lv['add']) / 2, r'$R$' + '\nresidual', fontsize=7,
        color='#c0504d', va='center')
ax.annotate('', xy=(xs['AB'] - .62, lv['AB']), xytext=(xs['AB'] - .62, 0),
            arrowprops=dict(arrowstyle='<->', lw=1.1, color='#666666'))
ax.text(xs['AB'] - 1.5, lv['AB'] / 2, r'$T$' + '\ntotal', fontsize=7, color='#555555', va='center')
ax.text(5.0, 3.72, r'$R = Y_{AB}-(Y_A+Y_B-Y_{ctrl})$      $T = Y_{AB}-Y_{ctrl}$',
        fontsize=7.6, ha='center')
ax.text(5.0, 3.25, r'$\mathrm{MSE_{additive}} \equiv \overline{R^2}$        '
                   r'$\mathrm{MSE_{no\text{-}change}} \equiv \overline{T^2}$',
        fontsize=7.6, ha='center', color='#1f4e79')

# B: identity verification -- OBSERVED baseline MSE (from predictions) vs decomposition term
ax = fig.add_subplot(gs[0, 2]); panel(ax, 'b')
idc = pd.read_csv(F + '_identity_check.csv')
ax.scatter(idc.term_R2, idc.mse_additive_model, s=8, facecolors='none', edgecolors='#1f4e79',
           marker='o', lw=.6, label=r'Additive vs $\overline{R^2}$')
ax.scatter(idc.term_T2, idc.mse_no_change, s=8, facecolors='none', edgecolors='#c0504d',
           marker='^', lw=.6, label=r'No-change vs $\overline{T^2}$')
lim = [min(idc.term_R2.min(), idc.term_T2.min()) * .7,
       max(idc.term_R2.max(), idc.term_T2.max()) * 1.4]
ax.plot(lim, lim, 'k--', lw=.7, zorder=0)
ax.set(xscale='log', yscale='log', xlim=lim, ylim=lim,
       xlabel='decomposition term', ylabel='observed baseline MSE')
ax.set_title('Baseline error IS the decomposition\nterm (max dev. 8.7e-10; 0.0 exact)', fontsize=7.5)
ax.legend(fontsize=5.8, loc='upper left')

# C: residual fraction
ax = fig.add_subplot(gs[1, 0]); panel(ax, 'c')
ax.hist(res.residual_fraction, bins=22, color='#4878a8', ec='w', lw=.4)
ax.axvline(res.residual_fraction.median(), color='k', ls='-', lw=1.2)
ax.axvline(1.0, color='#c0504d', ls=':', lw=1.1)
ax.set(xlabel=r'$\mathrm{RMS}(R)\,/\,\mathrm{RMS}(T)$', ylabel='perturbations')
ax.set_title('Residual is a large share of\nthe response (median %.3f)' % res.residual_fraction.median(),
             fontsize=7.5)

# D: residual vs total
ax = fig.add_subplot(gs[1, 1]); panel(ax, 'd')
rvm = pd.read_csv(P4 + 'residual_vs_magnitude.csv').iloc[0]
ax.scatter(res.total_rms, res.residual_rms, s=9, c='#4878a8', marker='o', alpha=.8)
lim = [0, res.total_rms.max() * 1.05]
ax.plot(lim, lim, 'k--', lw=.7)
ax.set(xlabel=r'total magnitude $\mathrm{RMS}(T)$', ylabel=r'residual $\mathrm{RMS}(R)$', xlim=lim)
ax.set_title(r'$\rho$=%.2f [%.2f, %.2f]' % (rvm.spearman, rvm.boot_lo, rvm.boot_hi) +
             '\nnot a proxy for response size', fontsize=7.5)

# E: residual magnitude distribution
ax = fig.add_subplot(gs[1, 2]); panel(ax, 'e')
ax.hist(res.residual_rms, bins=22, color='#c0504d', ec='w', lw=.4)
ax.axvline(res.residual_rms.median(), color='k', lw=1.2)
ax.set(xlabel=r'$\mathrm{RMS}(R)$', ylabel='perturbations')
ax.set_title('Residual magnitude\n(median %.4f, n=%d)' % (res.residual_rms.median(), N), fontsize=7.5)
fig.savefig(F + 'Figure1_framework_decomposition.png', bbox_inches='tight')
plt.close(fig)

# =========================================================================
# FIGURE 2 - deep models do not outperform the additive baseline
# =========================================================================
fig = plt.figure(figsize=(7.2, 3.5))
gs = fig.add_gridspec(1, 3, width_ratios=[1.45, 1.0, .85], wspace=.42)

# A: per-perturbation paired advantage distribution
ax = fig.add_subplot(gs[0, 0]); panel(ax, 'a', dx=-.20)
show = ['geneformer', 'gears', 'scbert', 'uce', 'scfoundation', 'scgpt']
bmean = bt4[bt4.quantity == 'mean_advantage'].set_index('method')
rng = np.random.default_rng(3)
for i, m in enumerate(show):
    v = mv[m].values
    ax.scatter(v, i + rng.uniform(-.16, .16, len(v)), s=3.2, color=STY[m][2], alpha=.42,
               edgecolors='none', zorder=2)
    e, lo, hi = bmean.loc[m, ['estimate', 'lo', 'hi']]
    ax.plot([lo, hi], [i, i], color='k', lw=2.0, zorder=4, solid_capstyle='butt')
    ax.plot([e], [i], marker=STY[m][0], color='k', ms=5, zorder=5, mfc='w', mew=1.2)
ax.axvline(0, color='k', lw=1.1)
ax.set(yticks=range(len(show)), yticklabels=[NAME[m] for m in show],
       xlabel=r'per-perturbation advantage  $\mathrm{MSE_{additive}}-\mathrm{MSE_{model}}$',
       xlim=(-0.055, 0.022))
ax.set_title('Deep models trail the additive baseline', fontsize=7.8, pad=7)
ax.set_ylim(-1.0, len(show) - .45)
ax.text(0.0035, -.72, 'model better', fontsize=6, color='#2e7d32', ha='left')
ax.text(-0.0035, -.72, 'additive better', fontsize=6, color='#c0504d', ha='right')

# B: per-seed consistency
ax = fig.add_subplot(gs[0, 1]); panel(ax, 'b')
show2 = show + ['cpa']
for i, m in enumerate(show2):
    x = sd4[sd4.method == m].mean_advantage.values
    ax.plot(x, [i] * len(x), marker=STY[m][0], ls='none', color=STY[m][2], ms=3.6, mew=.6)
    ax.plot([x.min(), x.max()], [i, i], color='#999', lw=.8, zorder=1)
ax.axvline(0, color='k', lw=1.1)
ax.set(yticks=range(len(show2)), yticklabels=[NAME[m] for m in show2],
       xlabel='mean advantage per seed', xlim=(-0.026, 0.004))
ax.set_ylim(-1.0, len(show2) - .45)
ax.set_title('0 of 35 model $\\times$ seed\ncombinations is positive', fontsize=7.8, pad=7)

# C: fraction of perturbations beating additive
ax = fig.add_subplot(gs[0, 2]); panel(ax, 'c')
prim4 = pd.read_csv(P4 + 'residual_partial_correlation.csv').set_index('method')
fr = [prim4.loc[m, 'frac_pert_beating_additive'] * 100 for m in show2]
ax.barh(range(len(show2)), fr, .62, color=[STY[m][2] for m in show2], ec='k', lw=.4)
ax.axvline(50, color='k', ls='--', lw=.8)
for i, v in enumerate(fr):
    ax.text(v + 1.5, i, '%.1f%%' % v, fontsize=6, va='center')
ax.set(yticks=range(len(show2)), yticklabels=['' for _ in show2],
       xlabel='% of 122 perturbations\nbeating additive', xlim=(0, 62))
ax.set_ylim(-1.0, len(show2) - .45)
ax.set_title('A minority in\nevery case', fontsize=7.8, pad=7)
fig.savefig(F + 'Figure2_model_vs_additive.png', bbox_inches='tight')
plt.close(fig)

# =========================================================================
# FIGURE 3 - do models recover the non-additive component?
# =========================================================================
fig = plt.figure(figsize=(7.2, 3.4))
gs = fig.add_gridspec(1, 3, wspace=.34)

ax = fig.add_subplot(gs[0, 0]); panel(ax, 'a')
for m in ['additive_plus_loo_residual', 'geneformer', 'gears', 'scbert', 'scfoundation',
          'scgpt', 'no_change', 'additive_model']:
    d = q4[q4.method == m].set_index('quintile').loc[Q]
    styled(ax, m, range(5), d.mse.values, lw=1.8 if m == 'additive_model' else 1.1)
ax.set(xticks=range(5), xticklabels=Q, yscale='log',
       xlabel='residual-magnitude quintile', ylabel='MSE')
ax.set_title('Error rises with non-additivity', fontsize=7.6, pad=7)
ax.legend(fontsize=5.2, ncol=1, loc='lower right', handlelength=1.6)

ax = fig.add_subplot(gs[0, 1]); panel(ax, 'b')
for m in ['additive_plus_loo_residual', 'geneformer', 'gears', 'scbert', 'scfoundation', 'scgpt']:
    d = q4[q4.method == m].set_index('quintile').loc[Q]
    styled(ax, m, range(5), d.advantage.values)
    ax.fill_between(range(5), d.adv_lo.values, d.adv_hi.values, color=STY[m][2], alpha=.12, lw=0)
ax.axhline(0, color='k', lw=1.3)
ax.set(xticks=range(5), xticklabels=Q, xlabel='residual-magnitude quintile',
       ylabel=r'$\mathrm{MSE_{additive}}-\mathrm{MSE_{model}}$')
ax.set_title('The crossing test', fontsize=7.6, pad=7)
ax.legend(fontsize=5.2, loc='lower left', handlelength=1.6)

ax = fig.add_subplot(gs[0, 2]); panel(ax, 'c')
for m in ['additive_plus_loo_residual', 'geneformer', 'gears', 'scbert', 'scfoundation', 'scgpt']:
    d = q4[q4.method == m].set_index('quintile').loc[Q]
    styled(ax, m, range(5), d.frac_pert_beating_additive.values * 100)
ax.axhline(50, color='k', ls='--', lw=.8)
ax.set(xticks=range(5), xticklabels=Q, xlabel='residual-magnitude quintile',
       ylabel='% perturbations beating additive', ylim=(-3, 90))
ax.set_title('Geneformer reaches 64% at R5', fontsize=7.6, pad=7)
fig.savefig(F + 'Figure3_residual_regimes.png', bbox_inches='tight')
plt.close(fig)

# =========================================================================
# FIGURE 4 - the Geneformer exception is gene-localised
# =========================================================================
fig = plt.figure(figsize=(7.2, 3.3))
gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.05, .8], wspace=.55)

ax = fig.add_subplot(gs[0, 0]); panel(ax, 'a', dx=-.24)
gg = gene4[~gene4.gene_set.str.contains('advantage')].pivot(index='method', columns='gene_set', values='mse')
ms = ['additive_model', 'geneformer', 'gears', 'scfoundation', 'scbert', 'uce', 'scgpt', 'no_change']
gg = gg.loc[ms]
y = np.arange(len(ms))
ax.barh(y - .2, gg.high_residual_genes, .4, color='#c0504d', ec='k', lw=.4, label=r'top 20% $|R|$ genes')
ax.barh(y + .2, gg.low_residual_genes, .4, color='#a8c4dc', ec='k', lw=.4, hatch='///', label='remaining 80%')
ax.set(yticks=y, yticklabels=[NAME[m] for m in ms], xlabel='MSE')
ax.set_title('Gene-level error split\n(fixed within-perturbation p80 rule)', fontsize=7.5)
ax.legend(fontsize=5.8, loc='lower right')

ax = fig.add_subplot(gs[0, 1]); panel(ax, 'b')
ga = gene4[gene4.gene_set == 'high_residual_genes__advantage_vs_additive'].set_index('method')
gl = gene4[gene4.gene_set == 'low_residual_genes__advantage_vs_additive'].set_index('method')
ms2 = ['geneformer', 'gears', 'scfoundation', 'scbert', 'uce', 'scgpt']
y = np.arange(len(ms2))
ax.barh(y - .2, ga.loc[ms2, 'mse'], .4, color='#c0504d', ec='k', lw=.4,
        xerr=[ga.loc[ms2, 'mse'] - ga.loc[ms2, 'lo'], ga.loc[ms2, 'hi'] - ga.loc[ms2, 'mse']],
        error_kw=dict(lw=.7, capsize=1.6), label=r'top 20% $|R|$ genes')
ax.barh(y + .2, gl.loc[ms2, 'mse'], .4, color='#a8c4dc', ec='k', lw=.4, hatch='///',
        xerr=[gl.loc[ms2, 'mse'] - gl.loc[ms2, 'lo'], gl.loc[ms2, 'hi'] - gl.loc[ms2, 'mse']],
        error_kw=dict(lw=.7, capsize=1.6), label='remaining 80%')
ax.axvline(0, color='k', lw=1.1)
ax.set(yticks=y, yticklabels=[NAME[m] for m in ms2],
       xlabel=r'$\mathrm{MSE_{additive}}-\mathrm{MSE_{model}}$')
ax.set_title('Only Geneformer beats additive\nwhere additivity fails', fontsize=7.5, pad=7)
ax.set_ylim(-1.05, len(ms2) - .4)
ax.legend(fontsize=5.8, loc='lower left', bbox_to_anchor=(0.0, -0.03))
ax.text(-0.0245, 0.55, '+0.0089\n[+0.0038, +0.0142]', fontsize=5.8, color='#c0504d', va='center')

ax = fig.add_subplot(gs[0, 2]); panel(ax, 'c', dx=-.30)
gain = ga.loc['geneformer', 'mse'] * 0.2
loss = gl.loc['geneformer', 'mse'] * 0.8
net = mv['geneformer'].mean()
bars = [gain, loss, gain + loss]
ax.bar(range(3), bars, .58, color=['#2e7d32', '#c0504d', '#333333'], ec='k', lw=.5)
ax.axhline(0, color='k', lw=1.1)
for i, v in enumerate(bars):
    ax.text(i, v + (.00022 if v > 0 else -.00028), '%+.4f' % v, ha='center', fontsize=6.2,
            va='bottom' if v > 0 else 'top')
ax.set(xticks=range(3), xticklabels=['top\n20%', 'other\n80%', 'net'],
       ylabel='contribution to advantage', ylim=(-0.0032, 0.0026))
ax.set_title('Geneformer loses the trade\n(overall %+.5f)' % net, fontsize=7.5, pad=7)
fig.savefig(F + 'Figure4_geneformer_exception.png', bbox_inches='tight')
plt.close(fig)

# =========================================================================
# FIGURE 5 - candidate explanations for apparent model advantage
# =========================================================================
fig = plt.figure(figsize=(7.2, 4.8))
gs = fig.add_gridspec(2, 3, hspace=.62, wspace=.42)

# A: synergy ROC vs model-free controls
ax = fig.add_subplot(gs[0, 0]); panel(ax, 'a')
syn = pd.read_csv(P3B + 'per_model_metrics_synergy.csv').set_index('method')
mf = pd.read_csv(P3B + 'controls_model_free.csv')
es = mf[(mf.control == 'effect_size_only') & (mf.target == 'is_synergy')].roc_auc.iloc[0]
rc = mf[(mf.control == 'random') & (mf.target == 'is_synergy')].roc_auc.iloc[0]
ms3 = ['geneformer', 'cpa', 'gears', 'scfoundation', 'additive_model', 'uce', 'scbert', 'scgpt', 'no_change']
v = [syn.loc[m, 'roc_auc'] for m in ms3]
ax.barh(range(len(ms3)), v, .62, color=[STY[m][2] for m in ms3], ec='k', lw=.4)
ax.axvline(es, color='#c0504d', lw=1.5)
ax.axvline(0.5, color='k', ls='--', lw=.8)
ax.text(es + .008, 2.2, 'effect size only\n(no model) %.3f' % es, fontsize=5.8, color='#c0504d')
ax.set(yticks=range(len(ms3)), yticklabels=[NAME[m] for m in ms3], xlim=(0.2, 0.82),
       xlabel='Synergy ROC-AUC')
ax.set_title('No model beats a model-free\neffect-size score', fontsize=7.5)

# B: permutation control
ax = fig.add_subplot(gs[0, 1]); panel(ax, 'b')
pc = pd.read_csv(P3B + 'controls_permutation.csv')
pc = pc[pc.target == 'is_synergy'].pivot(index='method', columns='condition', values='roc_auc')
ms4 = [m for m in ['geneformer', 'cpa', 'scfoundation', 'gears', 'uce', 'scbert', 'scgpt'] if m in pc.index]
d = (pc.loc[ms4, 'real'] - pc.loc[ms4, 'permuted'])
ax.barh(range(len(ms4)), d.values, .62, color=[STY[m][2] for m in ms4], ec='k', lw=.4)
ax.axvline(0, color='k', lw=1.1)
ax.set(yticks=range(len(ms4)), yticklabels=[NAME[m] for m in ms4],
       xlabel=r'$\Delta$ROC (real $-$ within-gene permuted)')
ax.set_title('Only Geneformer retains\nperturbation-specific signal', fontsize=7.5)

# C: geneformer enrichment with CI
ax = fig.add_subplot(gs[0, 2]); panel(ax, 'c')
bc = pd.read_csv(P3B + 'bootstrap_ci_synergy.csv').set_index('method')
ms5 = ['geneformer', 'scfoundation', 'gears', 'additive_model', 'uce', 'cpa', 'scgpt', 'no_change']
e = bc.loc[ms5, 'enrichment_at_N']
ax.barh(range(len(ms5)), e.values, .62, color=[STY[m][2] for m in ms5], ec='k', lw=.4,
        xerr=[e.values - bc.loc[ms5, 'enr_ci_low'].values,
              bc.loc[ms5, 'enr_ci_high'].values - e.values],
        error_kw=dict(lw=.7, capsize=1.6))
ax.axvline(6.59, color='#c0504d', lw=1.5)
ax.axvline(1, color='k', ls='--', lw=.8)
ax.text(6.9, 1.6, 'effect size\nonly 6.59', fontsize=5.8, color='#c0504d')
ax.set(yticks=range(len(ms5)), yticklabels=[NAME[m] for m in ms5], xlabel='Synergy enrichment@N')
ax.set_title('The one model-specific positive\n(bootstrap over perturbations)', fontsize=7.5)

# D: reliability - accuracy improves, interaction detection degrades
ax = fig.add_subplot(gs[1, 0]); panel(ax, 'd')
rel = pd.read_csv(P5 + 'per_model_reliability_metrics.csv')
rel = rel[rel.ranker == 'reliability']
fr = [1.0, 0.5, 0.3, 0.2, 0.1]
for m in ['geneformer', 'gears', 'scfoundation', 'scgpt']:
    d = rel[rel.method == m].set_index('fraction').loc[fr]
    styled(ax, m, range(5), d.mse.values)
ax.set(xticks=range(5), xticklabels=['100%', '50%', '30%', '20%', '10%'],
       xlabel='most-reliable predictions retained', ylabel='MSE', yscale='log')
ax.set_title('Reliability filtering improves\naccuracy (Geneformer 2.8$\\times$)', fontsize=7.5)
ax.legend(fontsize=5.6)

ax = fig.add_subplot(gs[1, 1]); panel(ax, 'e')
for m in ['geneformer', 'gears', 'scfoundation', 'scgpt']:
    d = rel[rel.method == m].set_index('fraction').loc[fr]
    styled(ax, m, range(5), d.syn_roc_auc.values)
ax.axhline(0.5, color='k', ls='--', lw=.9)
ax.set(xticks=range(5), xticklabels=['100%', '50%', '30%', '20%', '10%'],
       xlabel='most-reliable predictions retained', ylabel='Synergy ROC-AUC')
ax.set_title('...while degrading interaction\ndetection to chance', fontsize=7.5)

# F: efficiency and breadth partial correlations
ax = fig.add_subplot(gs[1, 2]); panel(ax, 'f')
eff = pd.read_csv(P3A + 'effect_size_control.csv')
eff = eff[eff.baseline == 'no_change'].set_index('method')
br = pd.read_csv(P3AS + 'breadth_primary.csv')
brn = br[br.outcome == 'advantage_vs_no_change'].set_index('method')
bra = br[br.outcome == 'advantage_vs_additive_model'].set_index('method')
ms6 = ['geneformer', 'gears', 'scgpt', 'scfoundation', 'scbert', 'uce']
y = np.arange(len(ms6))
ax.barh(y - .26, eff.loc[ms6, 'rho_eff_raw'], .24, color='#a8c4dc', ec='k', lw=.35,
        label='efficiency, raw')
ax.barh(y - .02, eff.loc[ms6, 'rho_eff_partial_on_em'], .24, color='#1f4e79', ec='k', lw=.35,
        label='efficiency | magnitude')
ax.barh(y + .22, bra.loc[ms6, 'rho_breadth_partial_on_magnitude'], .24, color='#c0504d', ec='k',
        lw=.35, hatch='///', label='breadth | magnitude,\nvs additive')
ax.axvline(0, color='k', lw=1.1)
ax.set(yticks=y, yticklabels=[NAME[m] for m in ms6], xlabel=r'Spearman $\rho$')
ax.set_title('Efficiency and breadth do not\nsurvive as model-quality signals', fontsize=7.5)
ax.legend(fontsize=5.2, loc='upper left', bbox_to_anchor=(0.0, -0.28), ncol=2)
fig.savefig(F + 'Figure5_candidate_explanations.png', bbox_inches='tight')
plt.close(fig)

print('main figures written to', F)
for f in sorted(os.listdir(F)):
    print('  ', f)
