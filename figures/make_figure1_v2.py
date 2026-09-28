"""Figure 1 v2 - evaluation framework carrying the E1-E4 estimand distinction.

Conceptual core: residual-space shape information (E4) does not imply residual error
reduction (E3). Built from existing outputs only.
"""
import os
os.makedirs('results/figures', exist_ok=True)
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from scipy import stats

P4 = 'experiments/p4_conditional/outputs/'
F = 'results/figures/'
plt.rcParams.update({'figure.dpi': 200, 'savefig.dpi': 600, 'font.size': 7.5, 'axes.grid': True, 'grid.alpha': .22,
                     'grid.linewidth': .5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': .7, 'legend.frameon': False, 'font.family': 'DejaVu Sans'})

res = pd.read_csv(P4 + 'residual_summary.csv')
rvm = pd.read_csv(P4 + 'residual_vs_magnitude.csv').iloc[0]
mc = pd.read_csv('results/metric_robustness/metric_comparison.csv')
idc = pd.read_csv(P4 + 'identity_check.csv')
N = len(res)

NAME = {'additive_model': 'Additive', 'no_change': 'No-change', 'geneformer': 'Geneformer',
        'gears': 'GEARS', 'scgpt': 'scGPT', 'scfoundation': 'scFoundation', 'scbert': 'scBERT',
        'uce': 'UCE', 'cpa': 'CPA'}


def panel(ax, letter, dx=-0.17, dy=1.07):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=10, fontweight='bold', va='top')


fig = plt.figure(figsize=(7.2, 6.3))
gs = fig.add_gridspec(3, 3, height_ratios=[1.25, .95, 1.05], hspace=.95, wspace=.42)

# ---- a: decomposition schematic ----------------------------------------
ax = fig.add_subplot(gs[0, :2]); ax.axis('off'); panel(ax, 'a', dx=-.03, dy=1.03)
ax.set_xlim(0, 10); ax.set_ylim(-1.25, 7.6)
lv = {'ctrl': .55, 'A': 1.5, 'B': 1.15, 'add': 2.1, 'AB': 2.95}
xs = {'ctrl': .8, 'A': 2.1, 'B': 3.1, 'add': 5.0, 'AB': 7.3}
for k, lab, col in [('ctrl', r'$Y_{ctrl}$', '#999999'), ('A', r'$Y_A$', '#4878a8'),
                    ('B', r'$Y_B$', '#4878a8'), ('add', r'$Y_{add}$', '#000000'),
                    ('AB', r'$Y_{AB}$', '#c0504d')]:
    ax.add_patch(Rectangle((xs[k] - .38, 0), .76, lv[k], fc=col, ec='none',
                           alpha=.35 if k != 'add' else .16))
    ax.plot([xs[k] - .38, xs[k] + .38], [lv[k]] * 2, color=col, lw=1.7)
    ax.text(xs[k], -.30, lab, ha='center', fontsize=8.5)
ax.text(xs['add'], -1.0, r'$=Y_A+Y_B-Y_{ctrl}$', ha='center', fontsize=7.4, color='#444')
ax.plot([xs['add'] - .38, xs['AB'] + .45], [lv['add']] * 2, color='k', lw=.7, ls='--')
ax.annotate('', xy=(xs['AB'] + .70, lv['AB']), xytext=(xs['AB'] + .70, lv['add']),
            arrowprops=dict(arrowstyle='<->', lw=1.4, color='#c0504d'))
ax.text(xs['AB'] + .88, (lv['AB'] + lv['add']) / 2, r'$R$', fontsize=9.5, color='#c0504d',
        va='center', fontweight='bold')
ax.text(xs['AB'] + .88, (lv['AB'] + lv['add']) / 2 - .42, 'residual', fontsize=7.2, color='#c0504d',
        va='center')
ax.annotate('', xy=(xs['AB'] - .66, lv['AB']), xytext=(xs['AB'] - .66, 0),
            arrowprops=dict(arrowstyle='<->', lw=1.1, color='#666'))
ax.text(xs['AB'] - 1.62, lv['AB'] / 2 - .35, r'$T$' + '\ntotal', fontsize=7.4, color='#555', va='center')
ax.text(5.0, 7.25, r'$R = Y_{AB}-Y_{add}$        $T = Y_{AB}-Y_{ctrl}$', fontsize=8.6, ha='center')
ax.text(5.0, 6.15, r'$\mathrm{MSE_{additive}} \equiv \overline{R^2}$          '
                   r'$\mathrm{MSE_{no\text{-}change}} \equiv \overline{T^2}$',
        fontsize=8.6, ha='center', color='#1f4e79')
ax.text(5.0, 5.05, 'the two baselines\' errors are the two decomposition terms',
        fontsize=7.2, ha='center', color='#1f4e79', style='italic')

# ---- b: the four estimands ---------------------------------------------
ax = fig.add_subplot(gs[0, 2]); ax.axis('off'); panel(ax, 'b', dx=-.10, dy=1.03)
ax.set_xlim(0, 10); ax.set_ylim(-.4, 10.8)
rowsE = [('E1', 'overall error', 'MSE, MAE', '#333333'),
         ('E2', 'control-relative', r'Pearson($\Delta$ctrl)', '#1f4e79'),
         ('E3', 'residual ERROR', r'R$^2$($\Delta$add)', '#2e7d32'),
         ('E4', 'residual SHAPE', r'Pearson($\Delta$add)', '#c0504d')]
for i, (tag, nm, met, col) in enumerate(rowsE):
    y = 9.2 - i * 2.45
    ax.add_patch(FancyBboxPatch((0.1, y - 1.85), 9.6, 1.95, boxstyle='round,pad=0.06',
                                fc=col, ec=col, alpha=.11, lw=.8))
    ax.text(.75, y - .55, tag, fontsize=10, fontweight='bold', color=col, va='center')
    ax.text(2.6, y - .38, nm, fontsize=8.0, va='center', fontweight='bold')
    ax.text(2.6, y - 1.38, met, fontsize=7.2, va='center', color=col)
ax.plot([0.1, 9.7], [1.35, 1.35], color='none')
ax.text(5.0, 10.4, 'Four estimands', fontsize=9, ha='center', fontweight='bold')

# ---- c: identity verification ------------------------------------------
ax = fig.add_subplot(gs[1, 0]); panel(ax, 'c', dx=-.30, dy=1.36)
ax.scatter(idc.term_R2, idc.mse_additive_model, s=7, facecolors='none', edgecolors='#1f4e79',
           marker='o', lw=.55, label=r'Additive vs $\overline{R^2}$')
ax.scatter(idc.term_T2, idc.mse_no_change, s=7, facecolors='none', edgecolors='#c0504d',
           marker='^', lw=.55, label=r'No-change vs $\overline{T^2}$')
lim = [min(idc.term_R2.min(), idc.term_T2.min()) * .7,
       max(idc.term_R2.max(), idc.term_T2.max()) * 1.4]
ax.plot(lim, lim, 'k--', lw=.7, zorder=0)
ax.set(xscale='log', yscale='log', xlim=lim, ylim=lim, xlabel='decomposition term',
       ylabel='observed baseline MSE')
dev_r = np.abs(idc.mse_additive_model - idc.term_R2).max()
dev_t = np.abs(idc.mse_no_change - idc.term_T2).max()
ax.set_title('Identities hold exactly\n(max dev. %.1e; %.1e)' % (dev_r, dev_t), fontsize=7.3, pad=6)
ax.legend(fontsize=5.5, loc='upper left')

# ---- d: residual fraction ----------------------------------------------
ax = fig.add_subplot(gs[1, 1]); panel(ax, 'd', dx=-.30, dy=1.36)
ax.hist(res.residual_fraction, bins=22, color='#4878a8', ec='w', lw=.4)
ax.axvline(res.residual_fraction.median(), color='k', lw=1.2)
ax.axvline(1.0, color='#c0504d', ls=':', lw=1.1)
ax.set(xlabel=r'$\mathrm{RMS}(R)/\mathrm{RMS}(T)$', ylabel='perturbations')
ax.set_title('Non-additivity is substantial\nmedian %.3f (n=%d)' %
             (res.residual_fraction.median(), N), fontsize=7.3, pad=6)

# ---- e: residual vs total ----------------------------------------------
ax = fig.add_subplot(gs[1, 2]); panel(ax, 'e', dx=-.30, dy=1.36)
ax.scatter(res.total_rms, res.residual_rms, s=8, c='#4878a8', alpha=.8)
lim = [0, res.total_rms.max() * 1.05]
ax.plot(lim, lim, 'k--', lw=.7)
ax.set(xlabel=r'total $\mathrm{RMS}(T)$', ylabel=r'residual $\mathrm{RMS}(R)$', xlim=lim)
ax.set_title(r'$\rho$=%.2f [%.2f, %.2f]' % (rvm.spearman, rvm.boot_lo, rvm.boot_hi) +
             '\nnot a restatement of response size', fontsize=7.3, pad=6)

# ---- f: THE CONCEPTUAL CORE - E4 vs E3 ---------------------------------
ax = fig.add_subplot(gs[2, :]); panel(ax, 'f', dx=-.055, dy=1.10)
DEEP = ['geneformer', 'gears', 'scbert', 'uce', 'scfoundation', 'scgpt', 'cpa']
pa = mc[mc.metric == 'pearson_dadd'].set_index('method')
ra = mc[mc.metric == 'r2_dadd'].set_index('method')
x = np.arange(len(DEEP))
ax2 = ax.twinx(); ax2.grid(False)
b1 = ax.bar(x - .21, [pa.loc[m, 'estimate'] for m in DEEP], .42, color='#c0504d', ec='k', lw=.4,
            label=r'E4: Pearson($\Delta$add) — residual SHAPE (left)')
b2 = ax2.bar(x + .21, [ra.loc[m, 'estimate'] for m in DEEP], .42, color='#2e7d32', ec='k', lw=.4,
             hatch='///', label=r'E3: R$^2$($\Delta$add) — residual ERROR (right)')
b3 = ax.axhline(pa.loc['no_change', 'estimate'], color='#7f1010', ls='--', lw=1.3,
                label=r'no-change null for E4 (%.3f)' % pa.loc['no_change', 'estimate'])
ax2.axhline(0, color='#14591f', lw=1.2)
ax2.text(6.55, 0.14, 'additive (E3 = 0)', fontsize=6.0, color='#14591f')
ax.set(xticks=x, xticklabels=[NAME[m] for m in DEEP], ylim=(0, .52),
       ylabel=r'E4  Pearson($\Delta$add)')
ax2.set(ylim=(-6.2, .6), ylabel=r'E3  R$^2$($\Delta$add)')
ax2.spines['right'].set_visible(True)
ax.set_title(r'Residual-shape agreement (E4) is close to the no-change null (dashed line) and does not '
             r'imply residual-error reduction (E3; R$^2<0$ = worse than additive)', fontsize=7.4, pad=8)
h = [b1, b2, b3]
ax.legend(h, [x.get_label() for x in h], fontsize=6.3, loc='upper center',
          bbox_to_anchor=(0.5, -0.16), ncol=3)

for ext in ('png', 'pdf'):
    fig.savefig(F + 'Figure1_framework_decomposition.' + ext, bbox_inches='tight')
plt.close(fig)
print('Figure 1 v2 written')
