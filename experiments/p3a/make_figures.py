"""P3-A figures."""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

O = 'experiments/p3a/outputs/'
F = 'experiments/p3a/figures/'
os.makedirs(F, exist_ok=True)
plt.rcParams.update({'figure.dpi': 140, 'font.size': 9, 'axes.grid': True,
                     'grid.alpha': 0.25, 'axes.spines.top': False, 'axes.spines.right': False})

meta = pd.read_csv(O + 'perturbation_metadata.csv')
strat = pd.read_csv(O + 'per_model_efficiency_metrics.csv')
adv = pd.read_csv(O + 'model_vs_baseline.csv')
boot = pd.read_csv(O + 'bootstrap_ci.csv')
ctrl = pd.read_csv(O + 'effect_size_control.csv')
d2 = pd.read_csv(O + 'effect_size_control_2d.csv')
pp = pd.read_csv(O + 'per_seed_pert_metrics.csv')

DEEP = ['geneformer', 'gears', 'scgpt', 'scfoundation', 'scbert', 'uce', 'cpa']
BASE = ['additive_model', 'no_change']
COL = dict(zip(DEEP + BASE, plt.cm.tab10(np.linspace(0, 1, 10))[:9]))
Q = ['Q1', 'Q2', 'Q3', 'Q4', 'Q5']

# ---- fig1: efficiency distribution -------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
ax[0].hist(meta.efficiency, bins=25, color='#4878a8', edgecolor='w')
for q in np.quantile(meta.efficiency, [.2, .4, .6, .8]):
    ax[0].axvline(q, color='k', ls='--', lw=.8)
ax[0].set(xlabel='efficiency = min(RMS(A-ctrl), RMS(B-ctrl))', ylabel='n perturbations',
          title='Primary efficiency (n=%d)\nquintile cuts dashed' % len(meta))
ax[1].scatter(meta.eff_A, meta.eff_B, s=14, c=meta.efficiency, cmap='viridis')
lim = [0, max(meta.eff_A.max(), meta.eff_B.max()) * 1.05]
ax[1].plot(lim, lim, 'k--', lw=.7)
ax[1].set(xlabel='RMS(A-ctrl)  guide A', ylabel='RMS(B-ctrl)  guide B',
          title='Per-guide response magnitude', xlim=lim, ylim=lim)
r = stats.spearmanr(meta.efficiency, meta.effect_magnitude)
ax[2].scatter(meta.efficiency, meta.effect_magnitude, s=14, c='#c05a3c')
ax[2].set(xlabel='efficiency', ylabel='effect magnitude RMS(A+B-2ctrl)',
          title='Efficiency vs effect magnitude\nSpearman rho=%.3f (p=%.1e)' % (r.statistic, r.pvalue))
fig.tight_layout(); fig.savefig(F + 'fig1_efficiency_distribution.png'); plt.close(fig)

# ---- fig2: efficiency vs error -----------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for m in DEEP + BASE:
    d = strat[strat.method == m].set_index('stratum').loc[Q]
    ax[0].plot(range(5), d.mse, 'o-', color=COL[m], lw=2 if m in BASE else 1.2,
               ls='-' if m not in BASE else '--', label=m, ms=4)
ax[0].set(xticks=range(5), xticklabels=Q, xlabel='efficiency quintile (low -> high)',
          ylabel='MSE (perturbation-level mean)', yscale='log', title='Prediction error rises with efficiency\nfor every method')
ax[0].legend(fontsize=6.5, ncol=2)
sub = pp[pp.method.isin(['geneformer', 'additive_model', 'no_change'])]
for m, c in [('no_change', '#888'), ('additive_model', '#c05a3c'), ('geneformer', '#4878a8')]:
    d = sub[sub.method == m].groupby('pert_group')[['efficiency', 'mse']].mean()
    ax[1].scatter(d.efficiency, d.mse, s=10, alpha=.6, color=c, label=m)
ax[1].set(xlabel='efficiency', ylabel='MSE', yscale='log',
          title='Perturbation-level scatter')
ax[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig(F + 'fig2_efficiency_vs_error.png'); plt.close(fig)

# ---- fig3: model advantage vs efficiency -------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9), sharex=True)
for j, base in enumerate(BASE):
    b = boot[(boot.quantity == 'advantage') & (boot.baseline == base)]
    # cpa is an order of magnitude below everything else; plotting it flattens the rest.
    # It is drawn separately in fig5 and tabulated in RESULTS.md -- annotate rather than clip.
    for m in [x for x in DEEP if x != 'cpa'] + [x for x in BASE if x != base]:
        d = b[b.method == m].set_index('stratum').loc[Q]
        ax[j].plot(range(5), d.estimate, 'o-', color=COL[m], label=m, ms=4)
        ax[j].fill_between(range(5), d.lo, d.hi, color=COL[m], alpha=.15)
    cp = b[b.method == 'cpa'].set_index('stratum').loc[Q]
    ax[j].axhline(0, color='k', lw=.9)
    ax[j].set(xticks=range(5), xticklabels=Q, xlabel='efficiency quintile',
              ylabel='MSE(%s) - MSE(model)' % base,
              title='Advantage over %s\n(+ = model better; band = 95%% bootstrap CI)' % base)
    ax[j].legend(fontsize=6.5, ncol=2, loc='lower left')
    ax[j].annotate('cpa off scale: %.3f -> %.3f (Q1 -> Q5)' % (cp.estimate.iloc[0], cp.estimate.iloc[-1]),
                   xy=(0.02, 0.97), xycoords='axes fraction', fontsize=6.5,
                   color='#b04a8a', va='top')
fig.tight_layout(); fig.savefig(F + 'fig3_model_advantage_vs_efficiency.png'); plt.close(fig)

# ---- fig4: effect-size control -----------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.8))
c = ctrl[ctrl.baseline == 'no_change'].set_index('method').loc[DEEP + ['additive_model']]
x = np.arange(len(c))
ax[0].bar(x - .2, c.rho_eff_raw, .4, label='efficiency (raw)', color='#4878a8')
ax[0].bar(x + .2, c.rho_eff_partial_on_em, .4, label='efficiency | effect magnitude', color='#a8c4dc')
ax[0].axhline(0, color='k', lw=.9)
ax[0].set(xticks=x, ylabel='Spearman rho with advantage vs no_change',
          title='Efficiency signal vanishes when\neffect magnitude is partialled out')
ax[0].set_xticklabels(c.index, rotation=45, ha='right'); ax[0].legend(fontsize=7)
ax[1].bar(x - .2, c.rho_em_raw, .4, label='effect magnitude (raw)', color='#c05a3c')
ax[1].bar(x + .2, c.rho_em_partial_on_eff, .4, label='effect magnitude | efficiency', color='#e8a894')
ax[1].axhline(0, color='k', lw=.9)
ax[1].set(xticks=x, title='Effect magnitude survives the\nreverse control')
ax[1].set_xticklabels(c.index, rotation=45, ha='right'); ax[1].legend(fontsize=7)
g = d2[(d2.method == 'geneformer') & (d2.baseline == 'no_change')]
piv = g.pivot(index='em_t', columns='eff_t', values='advantage').loc[['low', 'mid', 'high'], ['low', 'mid', 'high']]
npv = g.pivot(index='em_t', columns='eff_t', values='n_pert').loc[['low', 'mid', 'high'], ['low', 'mid', 'high']]
im = ax[2].imshow(piv.values, cmap='RdBu_r', vmin=-abs(piv.values).max(), vmax=abs(piv.values).max())
for i in range(3):
    for j in range(3):
        ax[2].text(j, i, '%.4f\n(n=%d)' % (piv.values[i, j], npv.values[i, j]), ha='center', va='center', fontsize=7)
ax[2].set(xticks=range(3), xticklabels=['low', 'mid', 'high'], yticks=range(3),
          yticklabels=['low', 'mid', 'high'], xlabel='efficiency tertile',
          ylabel='effect-magnitude tertile', title='geneformer advantage vs no_change\nvaries down columns, not across rows')
fig.colorbar(im, ax=ax[2], shrink=.8)
fig.tight_layout(); fig.savefig(F + 'fig4_efficiency_effect_size_control.png'); plt.close(fig)

# ---- fig5: per-model efficiency panels ---------------------------------
ms = DEEP + ['additive_model']
fig, axs = plt.subplots(2, 4, figsize=(13, 6), sharex=True)
b = boot[(boot.quantity == 'advantage') & (boot.baseline == 'no_change')]
bm = boot[boot.quantity == 'mse']
for a, m in zip(axs.ravel(), ms):
    d = b[b.method == m].set_index('stratum').loc[Q]
    a.plot(range(5), d.estimate, 'o-', color=COL[m], ms=4)
    a.fill_between(range(5), d.lo, d.hi, color=COL[m], alpha=.2)
    a.axhline(0, color='k', lw=.9)
    a2 = a.twinx(); a2.grid(False)
    e = bm[bm.method == m].set_index('stratum').loc[Q]
    a2.plot(range(5), e.estimate, 's--', color='#999', ms=3, lw=1)
    a2.set_ylabel('MSE', color='#999', fontsize=7); a2.tick_params(labelsize=6, colors='#999')
    row = ctrl[(ctrl.method == m) & (ctrl.baseline == 'no_change')].iloc[0]
    a.set_title('%s\nrho=%.2f  ->  %.2f | effect mag. (p=%.2f)'
                % (m, row.rho_eff_raw, row.rho_eff_partial_on_em, row.p_eff_partial_on_em), fontsize=8)
    a.set(xticks=range(5), xticklabels=Q)
    a.tick_params(labelsize=7)
for a in axs.ravel()[len(ms):]:
    a.axis('off')
fig.supxlabel('efficiency quintile', fontsize=9)
fig.supylabel('advantage over no_change (solid, left)  /  MSE (grey dashed, right)', fontsize=8)
fig.tight_layout(); fig.savefig(F + 'fig5_per_model_efficiency.png'); plt.close(fig)
print('figures written to', F)
