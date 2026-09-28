"""Supplementary figure: metric robustness (Phase B)."""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

O, F = 'results/metric_robustness/', 'results/figures/'
plt.rcParams.update({'figure.dpi': 200, 'savefig.dpi': 600, 'font.size': 7.5, 'axes.grid': True, 'grid.alpha': .22,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})
NAME = {'additive_model': 'Additive', 'no_change': 'No-change', 'geneformer': 'Geneformer',
        'gears': 'GEARS', 'scgpt': 'scGPT', 'scfoundation': 'scFoundation', 'scbert': 'scBERT',
        'uce': 'UCE', 'cpa': 'CPA'}
DEEP = ['geneformer', 'gears', 'scbert', 'uce', 'scfoundation', 'scgpt', 'cpa']
mc = pd.read_csv(O + 'metric_comparison.csv')
nc = pd.read_csv(O + 'residual_space_vs_nochange.csv').set_index('method')
COL = dict(zip(DEEP, plt.cm.tab10(np.linspace(0, 1, 10))[:7]))


def panel(ax, l, dx=-.20):
    ax.text(dx, 1.13, l, transform=ax.transAxes, fontsize=10, fontweight='bold', va='top')


fig = plt.figure(figsize=(7.2, 3.3))
gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 1.0, 1.05], wspace=.62)

# a: advantage across the five non-degenerate metrics
ax = fig.add_subplot(gs[0, 0]); panel(ax, 'a', dx=-.17)
MET = ['mse', 'mae', 'pearson_dctrl', 'r2_dctrl', 'r2_dadd']
lab = ['MSE\nE1', 'MAE\nE1', 'Pearson\n' + r'$\Delta$ctrl  E2', r'R$^2$' + '\n' + r'$\Delta$ctrl  E2',
       r'R$^2$' + '\n' + r'$\Delta$add  E3']
x = np.arange(len(MET))
w = .115
for i, m in enumerate(DEEP):
    v = [mc[(mc.metric == k) & (mc.method == m)].advantage_vs_additive.iloc[0] for k in MET]
    v = [np.sign(a) * min(abs(a), 1.2) for a in v]
    ax.bar(x + (i - 3) * w, v, w, color=COL[m], ec='k', lw=.3, label=NAME[m])
ax.axhline(0, color='k', lw=1.2)
ax.set(xticks=x, xticklabels=lab, ylim=(-1.55, .18),
       ylabel='advantage vs additive\n(clipped at 1.2)')
ax.tick_params(axis='x', labelsize=6.2)
ax.set_title('No deep model is favoured on any of five metrics\n'
             '0 of 35 model-by-metric tests; 0 of 5 splits', fontsize=7.3, pad=6)
ax.legend(fontsize=5.5, ncol=4, loc='lower center', columnspacing=.9, handlelength=1.1)

# b: Pearson(dctrl) levels
ax = fig.add_subplot(gs[0, 1]); panel(ax, 'b', dx=-.42)
d = mc[mc.metric == 'pearson_dctrl'].set_index('method')
ms = ['additive_model'] + DEEP
y = np.arange(len(ms))
ax.barh(y, [d.loc[m, 'estimate'] for m in ms], .64,
        color=['#000000'] + [COL[m] for m in DEEP], ec='k', lw=.4)
ax.set(yticks=y, yticklabels=[NAME[m] for m in ms], xlabel=r'Pearson($\Delta$ctrl)', xlim=(0, 1.0))
ax.tick_params(axis='y', labelsize=6.5)
ax.set_title('E2: the shape metric raised in\nthe rebuttal literature\n'
             'additive 0.893 vs best model 0.778', fontsize=7.3, pad=6)

# c: Pearson(dadd) against the meaningful null
ax = fig.add_subplot(gs[0, 2]); panel(ax, 'c', dx=-.42)
y = np.arange(len(DEEP))
ax.barh(y, nc.loc[DEEP, 'advantage_vs_no_change'], .64,
        color=['#2e7d32' if nc.loc[m, 'beats_no_change'] else '#9aa8b4' for m in DEEP],
        ec='k', lw=.4,
        xerr=[nc.loc[DEEP, 'advantage_vs_no_change'] - nc.loc[DEEP, 'ci_lo'],
              nc.loc[DEEP, 'ci_hi'] - nc.loc[DEEP, 'advantage_vs_no_change']],
        error_kw=dict(lw=.7, capsize=1.6))
ax.axvline(0, color='k', lw=1.2)
ax.set(yticks=y, yticklabels=[NAME[m] for m in DEEP],
       xlabel=r'Pearson($\Delta$add) $-$ no-change null')
ax.tick_params(axis='y', labelsize=6.5)
ax.set_title('E4 against the meaningful null (0.3700)\n'
             'only scBERT/UCE clear it, by 0.04', fontsize=7.3, pad=6)

[fig.savefig(F + 'FigureS1_metric_robustness.' + e, bbox_inches='tight') for e in ('png', 'pdf')]
plt.close(fig)
print('supplementary metric figure written')
