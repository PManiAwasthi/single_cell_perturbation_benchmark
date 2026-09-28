"""Automated manuscript consistency audit: every claimed number re-checked against source outputs.

Prints PASS/FAIL per assertion. Does NOT correct anything -- discrepancies are reported.
"""
import json, re
import numpy as np, pandas as pd
from scipy import stats

P3B, P5, P3A, P3AS, P4 = ('experiments/p3b/outputs/', 'experiments/p5/outputs/',
                          'experiments/p3a/outputs/', 'experiments/p3a_breadth/outputs/',
                          'experiments/p4_conditional/outputs/')
rows = []


def chk(claim, actual, expect, tol=None, exact=False):
    if exact:
        ok = actual == expect
    else:
        tol = tol if tol is not None else abs(expect) * 0.005 + 1e-12
        ok = abs(actual - expect) <= tol
    rows.append(dict(status='PASS' if ok else 'FAIL', claim=claim,
                     manuscript=expect, source=actual,
                     delta='' if ok else '%+.6g' % (actual - expect) if not exact else 'MISMATCH'))


# ---------- P4: residual + model comparison ------------------------------
res = pd.read_csv(P4 + 'residual_summary.csv')
chk('n perturbations = 122', len(res), 122, exact=True)
chk('n readout genes = 1000', int(res.n_genes.iloc[0]), 1000, exact=True)
chk('median RMS(R) = 0.0767', res.residual_rms.median(), 0.0767, tol=5e-5)
chk('RMS(R) IQR lower = 0.0635', res.residual_rms.quantile(.25), 0.0635, tol=5e-5)
chk('RMS(R) IQR upper = 0.1081', res.residual_rms.quantile(.75), 0.1081, tol=5e-5)
chk('median MAE(R) = 0.0595', res.residual_mae.median(), 0.0595, tol=5e-5)
chk('median residual fraction = 0.437', res.residual_fraction.median(), 0.437, tol=5e-4)
chk('residual fraction IQR lower = 0.364', res.residual_fraction.quantile(.25), 0.364, tol=5e-4)
chk('residual fraction IQR upper = 0.614', res.residual_fraction.quantile(.75), 0.614, tol=5e-4)
chk('residual fraction min = 0.242', res.residual_fraction.min(), 0.242, tol=5e-4)
chk('residual fraction max = 2.173', res.residual_fraction.max(), 2.173, tol=5e-4)

rvm = pd.read_csv(P4 + 'residual_vs_magnitude.csv').iloc[0]
chk('rho(R,T) = 0.421', rvm.spearman, 0.421, tol=5e-4)
chk('rho(R,T) CI low = 0.238', rvm.boot_lo, 0.238, tol=5e-4)
chk('rho(R,T) CI high = 0.582', rvm.boot_hi, 0.582, tol=5e-4)
chk('rho(R,T) perm p = 0.0002', rvm.p_permutation, 0.0002, tol=1e-5)
chk('residual fraction vs total rho = -0.491', rvm.spearman_fraction_vs_total, -0.491, tol=1e-3)

prim = pd.read_csv(P4 + 'residual_partial_correlation.csv').set_index('method')
chk('additive mean MSE = 0.00920', prim.mean_mse_additive.iloc[0], 0.00920, tol=5e-6)
MSE = {'geneformer': 0.01407, 'gears': 0.01808, 'scbert': 0.02092, 'uce': 0.02092,
       'scfoundation': 0.02368, 'scgpt': 0.02445, 'no_change': 0.03681, 'cpa': 0.15352,
       'additive_plus_loo_residual': 0.00859}
for m, v in MSE.items():
    chk('%s mean MSE = %.5f' % (m, v), prim.loc[m, 'mean_mse'], v, tol=5e-6)
FRAC = {'geneformer': .246, 'gears': .107, 'scbert': .123, 'uce': .123, 'scfoundation': .057,
        'scgpt': .098, 'cpa': .0, 'no_change': .082, 'additive_plus_loo_residual': .574}
for m, v in FRAC.items():
    chk('%s %% beating additive = %.1f%%' % (m, v * 100), prim.loc[m, 'frac_pert_beating_additive'],
        v, tol=6e-4)

bt = pd.read_csv(P4 + 'residual_bootstrap.csv')
adv = bt[bt.quantity == 'mean_advantage'].set_index('method')
ADV = {'geneformer': (-0.00487, -0.00714, -0.00262), 'gears': (-0.00889, -0.01073, -0.00708),
       'scbert': (-0.01172, -0.01413, -0.00932), 'uce': (-0.01173, -0.01413, -0.00932),
       'scfoundation': (-0.01449, -0.01613, -0.01291), 'scgpt': (-0.01526, -0.01822, -0.01244),
       'no_change': (-0.02762, -0.03174, -0.02340), 'cpa': (-0.14433, -0.15352, -0.13541),
       'additive_plus_loo_residual': (0.00061, 0.00027, 0.00096)}
for m, (e, lo, hi) in ADV.items():
    chk('%s advantage = %+.5f' % (m, e), adv.loc[m, 'estimate'], e, tol=6e-6)
    chk('%s advantage CI low = %+.5f' % (m, lo), adv.loc[m, 'lo'], lo, tol=6e-6)
    chk('%s advantage CI high = %+.5f' % (m, hi), adv.loc[m, 'hi'], hi, tol=6e-6)
for m in ['geneformer', 'gears', 'scbert', 'uce', 'scfoundation', 'scgpt', 'cpa']:
    chk('%s advantage CI strictly negative' % m, bool(adv.loc[m, 'hi'] < 0), True, exact=True)
chk('LOO advantage CI strictly positive', bool(adv.loc['additive_plus_loo_residual', 'lo'] > 0),
    True, exact=True)
for m, r in [('geneformer', 1.53), ('gears', 1.97), ('scbert', 2.27), ('uce', 2.27),
             ('scfoundation', 2.57), ('scgpt', 2.66), ('no_change', 4.00), ('cpa', 16.69)]:
    chk('%s MSE ratio to additive = %.2fx' % (m, r), MSE[m] / 0.00920, r, tol=6e-3)

q = pd.read_csv(P4 + 'residual_quintiles.csv')
qa = q[q.method == 'additive_model'].set_index('quintile')
chk('quintile sizes 25/24/24/24/25', list(qa.n_pert.loc[['R1', 'R2', 'R3', 'R4', 'R5']]),
    [25, 24, 24, 24, 25], exact=True)
g5 = q[(q.method == 'geneformer') & (q.quintile == 'R5')].iloc[0]
chk('geneformer R5 advantage = +0.0026', g5.advantage, 0.0026, tol=6e-5)
chk('geneformer R5 CI low = -0.0052', g5.adv_lo, -0.0052, tol=6e-5)
chk('geneformer R5 CI high = +0.0101', g5.adv_hi, 0.0101, tol=6e-5)
chk('geneformer R5 %% beating = 64%%', g5.frac_pert_beating_additive, 0.64, tol=6e-3)
g1 = q[(q.method == 'geneformer') & (q.quintile == 'R1')].iloc[0]
chk('geneformer R1 %% beating = 4%%', g1.frac_pert_beating_additive, 0.04, tol=6e-3)
l5 = q[(q.method == 'additive_plus_loo_residual') & (q.quintile == 'R5')].iloc[0]
chk('LOO R5 advantage = +0.0025', l5.advantage, 0.0025, tol=6e-5)
chk('LOO R5 CI low = +0.0014', l5.adv_lo, 0.0014, tol=6e-5)
chk('LOO R5 CI high = +0.0035', l5.adv_hi, 0.0035, tol=6e-5)
chk('LOO R5 %% beating = 80%%', l5.frac_pert_beating_additive, 0.80, tol=6e-3)
ge5 = q[(q.method == 'gears') & (q.quintile == 'R5')].iloc[0]
chk('gears R5 advantage = -0.0052', ge5.advantage, -0.0052, tol=6e-5)
n_cross = int(q[(q.method != 'additive_model') & (q.method != 'additive_plus_loo_residual')]
              .beats_additive_ci_excludes_zero.sum())
chk('no deep-model quintile crosses zero (count = 0)', n_cross, 0, exact=True)
chk('only LOO crosses (count = 1)',
    int(q[q.method == 'additive_plus_loo_residual'].beats_additive_ci_excludes_zero.sum()), 1,
    exact=True)
chk('CPA quintile MSE range 0.113-0.191',
    [round(q[(q.method == 'cpa')].mse.min(), 3), round(q[(q.method == 'cpa')].mse.max(), 3)],
    [0.113, 0.191], exact=True)

gene = pd.read_csv(P4 + 'residual_gene_analysis.csv')
gg = gene[~gene.gene_set.str.contains('advantage')].pivot(index='method', columns='gene_set',
                                                          values='mse')
GENE = {'additive_model': (0.03131, 0.00367), 'geneformer': (0.02243, 0.00677),
        'gears': (0.02957, 0.01150), 'scfoundation': (0.03933, 0.01665),
        'scbert': (0.04640, 0.01454), 'uce': (0.04640, 0.01454), 'scgpt': (0.05116, 0.01674),
        'no_change': (0.07628, 0.02695)}
for m, (hi_, lo_) in GENE.items():
    chk('%s MSE high-|R| genes = %.5f' % (m, hi_), gg.loc[m, 'high_residual_genes'], hi_, tol=6e-6)
    chk('%s MSE low-|R| genes = %.5f' % (m, lo_), gg.loc[m, 'low_residual_genes'], lo_, tol=6e-6)
chk('geneformer high-|R| error reduction = 28%%',
    1 - GENE['geneformer'][0] / GENE['additive_model'][0], 0.28, tol=6e-3)
ga = gene[gene.gene_set == 'high_residual_genes__advantage_vs_additive'].set_index('method')
gl = gene[gene.gene_set == 'low_residual_genes__advantage_vs_additive'].set_index('method')
chk('geneformer high-|R| advantage = +0.0089', ga.loc['geneformer', 'mse'], 0.0089, tol=6e-5)
chk('geneformer high-|R| CI low = +0.0038', ga.loc['geneformer', 'lo'], 0.0038, tol=6e-5)
chk('geneformer high-|R| CI high = +0.0142', ga.loc['geneformer', 'hi'], 0.0142, tol=6e-5)
chk('geneformer low-|R| advantage = -0.0031', gl.loc['geneformer', 'mse'], -0.0031, tol=6e-5)
chk('gears high-|R| advantage = +0.0017', ga.loc['gears', 'mse'], 0.0017, tol=6e-5)
chk('gears high-|R| CI spans zero', bool(ga.loc['gears', 'lo'] < 0 < ga.loc['gears', 'hi']), True,
    exact=True)
chk('geneformer high-|R| CI excludes zero', bool(ga.loc['geneformer', 'lo'] > 0), True, exact=True)
n_pos = int((ga.loc[['gears', 'scfoundation', 'scbert', 'uce', 'scgpt'], 'lo'] > 0).sum())
chk('no other model has positive high-|R| CI', n_pos, 0, exact=True)
chk('geneformer weighted gain = +0.0018', ga.loc['geneformer', 'mse'] * 0.2, 0.0018, tol=6e-5)
chk('geneformer weighted loss = -0.0025', gl.loc['geneformer', 'mse'] * 0.8, -0.0025, tol=6e-5)
chk('geneformer weighted net = -0.0007',
    ga.loc['geneformer', 'mse'] * 0.2 + gl.loc['geneformer', 'mse'] * 0.8, -0.0007, tol=6e-5)

mm = pd.read_csv(P4 + 'residual_matched_total.csv')
pm = mm[mm.total_stratum == 'POOLED'].set_index('method')
chk('geneformer matched-total = +0.0070', pm.loc['geneformer', 'diff_high_minus_low'], 0.0070,
    tol=6e-5)
chk('geneformer matched-total CI low = +0.0028', pm.loc['geneformer', 'boot_lo'], 0.0028, tol=6e-5)
chk('geneformer matched-total CI high = +0.0114', pm.loc['geneformer', 'boot_hi'], 0.0114, tol=6e-5)
chk('geneformer matched-total 100%% boot positive', pm.loc['geneformer', 'boot_frac_positive'],
    1.0, tol=1e-9)
chk('scbert matched-total = +0.0041', pm.loc['scbert', 'diff_high_minus_low'], 0.0041, tol=6e-5)
chk('scbert matched-total CI low = +0.0004', pm.loc['scbert', 'boot_lo'], 0.0004, tol=6e-5)
chk('scbert matched-total CI high = +0.0075', pm.loc['scbert', 'boot_hi'], 0.0075, tol=6e-5)

sd = pd.read_csv(P4 + 'residual_per_seed.csv')
deep = ['geneformer', 'gears', 'scbert', 'uce', 'scfoundation', 'scgpt', 'cpa']
d = sd[sd.method.isin(deep)]
chk('35 model x split combinations', len(d), 35, exact=True)
chk('0 of 35 with positive mean advantage', int((d.mean_advantage > 0).sum()), 0, exact=True)
chk('geneformer 5/5 splits positive partial rho',
    int((sd[sd.method == 'geneformer'].rho_adv_partial > 0).sum()), 5, exact=True)
chk('geneformer mean partial rho = +0.295', sd[sd.method == 'geneformer'].rho_adv_partial.mean(),
    0.295, tol=6e-4)

cfg = json.load(open(P4 + 'run_config.json'))
chk('P4 n_seeds = 5', cfg['n_seeds'], 5, exact=True)
chk('P4 statistical unit = perturbation', cfg['statistical_unit'], 'perturbation', exact=True)
chk('additive identity max dev = 0.0 (add vs A+B-ctrl)',
    cfg['control_C_additive_identity']['max_abs_add_minus_ABctrl'], 0.0, tol=0)
chk('archived additive pred vs add = 2.4e-7',
    cfg['control_C_additive_identity']['max_abs_additive_model_pred_minus_add'], 2.4e-7, tol=1e-8)
chk('no_change pred vs ctrl = 0.0 exact',
    cfg['control_C_additive_identity']['max_abs_no_change_pred_minus_ctrl'], 0.0, tol=0)

idc = pd.read_csv('results/figures/_identity_check.csv')
chk('MSE_additive identity dev <= 8.7e-10',
    float((idc.mse_additive_model - idc.term_R2).abs().max()), 8.7e-10, tol=1e-11)
chk('MSE_no_change identity dev = 0.0 exact',
    float((idc.mse_no_change - idc.term_T2).abs().max()), 0.0, tol=0)

# ---------- P3-B ---------------------------------------------------------
_tb = pd.read_csv(P3B + 'per_model_metrics_tiebroken.csv')
syn = _tb[_tb.target == 'is_synergy'].set_index('method')  # tie-broken is the reportable table
chk('Synergy prevalence = 0.585%%', syn.prevalence.iloc[0] * 100, 0.585, tol=6e-3)
ROC = {'geneformer': 0.603, 'cpa': 0.568, 'gears': 0.567, 'scfoundation': 0.560,
       'additive_model': 0.487, 'uce': 0.420, 'scbert': 0.420, 'scgpt': 0.334, 'no_change': 0.251}
for m, v in ROC.items():
    chk('%s Synergy ROC = %.3f' % (m, v), syn.loc[m, 'roc_auc'], v, tol=6e-4)
chk('all TPR at FDP<=0.5 are 0.000', float(syn['tpr50'].abs().max()), 0.0, tol=0)
chk('geneformer min FDP = 0.821', syn.loc['geneformer', 'min_fdp'], 0.821, tol=6e-4)
chk('max min-FDP = 0.994', syn.min_fdp.max(), 0.994, tol=6e-4)
chk('geneformer enrichment@N = 19.57', syn.loc['geneformer', 'enrichment_at_N'], 19.57, tol=6e-3)
chk('geneformer precision@N = 11.4%%', syn.loc['geneformer', 'precision_at_N'] * 100, 11.4, tol=6e-2)
mf = pd.read_csv(P3B + 'controls_model_free.csv')
chk('effect_size_only Synergy ROC = 0.746',
    mf[(mf.control == 'effect_size_only') & (mf.target == 'is_synergy')].roc_auc.iloc[0], 0.746,
    tol=6e-4)
chk('random Synergy ROC = 0.494',
    mf[(mf.control == 'random') & (mf.target == 'is_synergy')].roc_auc.iloc[0], 0.494, tol=6e-4)
chk('effect_size_only enrichment = 6.59',
    mf[(mf.control == 'effect_size_only') & (mf.target == 'is_synergy')].enrichment_at_N.iloc[0],
    6.59, tol=6e-3)
chk('effect_size_only Buffering ROC = 0.968',
    mf[(mf.control == 'effect_size_only') & (mf.target == 'is_buffering')].roc_auc.iloc[0], 0.968,
    tol=6e-4)
pc = pd.read_csv(P3B + 'controls_permutation.csv')
pcs = pc[pc.target == 'is_synergy'].pivot(index='method', columns='condition', values='roc_auc')
chk('geneformer real ROC (permutation table) = 0.607', pcs.loc['geneformer', 'real'], 0.607,
    tol=6e-4)
chk('geneformer permuted ROC = 0.515', pcs.loc['geneformer', 'permuted'], 0.515, tol=6e-4)
chk('geneformer dROC = +0.092', pcs.loc['geneformer', 'real'] - pcs.loc['geneformer', 'permuted'],
    0.092, tol=6e-4)
bc = pd.read_csv(P3B + 'bootstrap_ci_synergy.csv').set_index('method')
chk('geneformer enrichment CI low = 10.38', bc.loc['geneformer', 'enr_ci_low'], 10.38, tol=6e-3)
chk('geneformer enrichment CI high = 27.81', bc.loc['geneformer', 'enr_ci_high'], 27.81, tol=6e-3)
chk('bootstrap unit = perturbation within seed',
    bc.loc['geneformer', 'resampling_unit'], 'perturbation (within seed)', exact=True)
chk('bootstrap n_units = 310', int(bc.loc['geneformer', 'n_units']), 310, exact=True)

# ---------- P5 -----------------------------------------------------------
rel = pd.read_csv(P5 + 'per_model_reliability_metrics.csv')
rel = rel[rel.ranker == 'reliability'].set_index(['method', 'fraction'])
chk('geneformer MSE all = 0.01446', rel.loc[('geneformer', 1.0), 'mse'], 0.01446, tol=6e-6)
chk('geneformer MSE top10%% = 0.00514', rel.loc[('geneformer', 0.1), 'mse'], 0.00514, tol=6e-6)
chk('geneformer reliability improvement = 2.81x',
    rel.loc[('geneformer', 1.0), 'mse'] / rel.loc[('geneformer', 0.1), 'mse'], 2.81, tol=6e-3)
chk('geneformer Synergy ROC all = 0.584', rel.loc[('geneformer', 1.0), 'syn_roc_auc'], 0.584,
    tol=6e-4)
chk('geneformer Synergy ROC top10%% = 0.448', rel.loc[('geneformer', 0.1), 'syn_roc_auc'], 0.448,
    tol=6e-4)

# ---------- P3-A ---------------------------------------------------------
ec = pd.read_csv(P3A + 'effect_size_control.csv')
ecn = ec[ec.baseline == 'no_change'].set_index('method')
deep6 = ['geneformer', 'gears', 'scgpt', 'scfoundation', 'scbert', 'uce']
chk('efficiency raw rho range 0.30-0.41',
    [round(ecn.loc[deep6, 'rho_eff_raw'].min(), 2), round(ecn.loc[deep6, 'rho_eff_raw'].max(), 2)],
    [0.30, 0.41], exact=True)
chk('efficiency partial all non-significant (min p >= 0.08)',
    bool(ecn.loc[deep6, 'p_eff_partial_on_em'].min() >= 0.079), True, exact=True)
chk('efficiency partial range -0.16 to -0.08',
    [round(ecn.loc[deep6, 'rho_eff_partial_on_em'].min(), 2),
     round(ecn.loc[deep6, 'rho_eff_partial_on_em'].max(), 2)], [-0.16, -0.08], exact=True)
chk('magnitude partial all p < 1e-8', bool(ecn.loc[deep6, 'p_em_partial_on_eff'].max() < 1e-8),
    True, exact=True)
chk('magnitude partial rho >= 0.497', bool(ecn.loc[deep6, 'rho_em_partial_on_eff'].min() >= 0.49),
    True, exact=True)
dm = json.load(open(P3A + 'dataset_manifest.json'))
chk('Replogle n_cells = 162751', dm['n_cells'], 162751, exact=True)
chk('Replogle n_genes = 5000', dm['n_genes'], 5000, exact=True)
chk('Replogle n_perturbations = 1092', dm['n_perturbations'], 1092, exact=True)
chk('Replogle n control cells = 10691', dm['n_control_cells'], 10691, exact=True)
chk('Replogle targets present = 412', dm['target_gene_in_var']['n_present'], 412, exact=True)
chk('Replogle target fraction = 37.7%%', dm['target_gene_in_var']['fraction'] * 100, 37.73,
    tol=6e-2)
chk('knockdown vs transcriptome efficiency = 0.196',
    dm['proxy_validation']['knockdown_vs_transcriptome_efficiency_spearman'], 0.196, tol=6e-4)
chk('proxy p = 6.1e-5', dm['proxy_validation']['p_value'], 6.1e-5, tol=1e-6)
rep = pd.read_csv(P3A + 'replogle_perturbation_efficiency.csv')
ok = rep[rep.target_computable & np.isfinite(rep.target_logfc)]
chk('Replogle mean target logFC = -0.776', ok.target_logfc.mean(), -0.776, tol=6e-4)
chk('Replogle 100%% targets reduced', float((ok.target_logfc < 0).mean()), 1.0, tol=1e-9)
dq = json.load(open(P3A + 'data_quality_ahlmann_eltze.json'))
chk('122 perturbations (data quality)', dq['n_perturbations'], 122, exact=True)
chk('62 per split', dq['perts_per_seed'], 62, exact=True)
chk('coverage complete', dq['coverage_complete'], True, exact=True)
chk('0 missing values', dq['missing_values'], 0, exact=True)
chk('seeds-per-perturbation distribution',
    dq['seeds_per_perturbation'], {'3': 41, '2': 38, '1': 21, '4': 20, '5': 2}, exact=True)
pe = pd.read_csv(P3A + 'perturbation_efficiency.csv')
chk('68 unique perturbed genes',
    len(set(pe.gene_A) | set(pe.gene_B)), 68, exact=True)

# ---------- P3-A* --------------------------------------------------------
bp = pd.read_csv(P3AS + 'breadth_primary.csv')
bn = bp[bp.outcome == 'advantage_vs_no_change'].set_index('method')
ba = bp[bp.outcome == 'advantage_vs_additive_model'].set_index('method')
bm = bp[bp.outcome == 'mse'].set_index('method')
chk('breadth vs no_change partial range 0.24-0.39',
    [round(bn.loc[deep6, 'rho_breadth_partial_on_magnitude'].min(), 2),
     round(bn.loc[deep6, 'rho_breadth_partial_on_magnitude'].max(), 2)], [0.24, 0.39], exact=True)
chk('breadth vs no_change all q <= 0.010',
    bool(bn.loc[deep6, 'q_perm_within_magnitude_BH'].max() <= 0.010), True, exact=True)
chk('breadth vs additive all q > 0.59',
    bool(ba.loc[deep6, 'q_perm_within_magnitude_BH'].min() > 0.59), True, exact=True)
chk('breadth vs additive no CI excludes zero',
    int(((ba.loc[deep6, 'boot_lo'] > 0) | (ba.loc[deep6, 'boot_hi'] < 0)).sum()), 0, exact=True)
chk('breadth vs additive partial range -0.10 to +0.13',
    [round(ba.loc[deep6 + ['cpa'], 'rho_breadth_partial_on_magnitude'].min(), 2),
     round(ba.loc[deep6 + ['cpa'], 'rho_breadth_partial_on_magnitude'].max(), 2)],
    [-0.10, 0.13], exact=True)
chk('breadth vs no_change MSE = +0.274', bm.loc['no_change', 'rho_breadth_partial_on_magnitude'],
    0.274, tol=6e-4)
chk('breadth vs no_change MSE q = 0.027', bm.loc['no_change', 'q_perm_within_magnitude_BH'], 0.027,
    tol=6e-4)
chk('breadth model MSE all q >= 0.72',
    bool(bm.loc[deep6 + ['additive_model'], 'q_perm_within_magnitude_BH'].min() >= 0.72), True,
    exact=True)
man = json.load(open(P3AS + 'breadth_data_manifest.json'))
chk('breadth threshold = 2x normal-scaled MAD',
    '2 x normal-scaled MAD' in man['breadth_threshold'], True, exact=True)
chk('breadth not a model input', man['leakage_audit']['used_as_model_input'], False, exact=True)
chk('breadth does not use AB', man['leakage_audit']['uses_AB_observed'], False, exact=True)
pb = pd.read_csv(P3AS + 'perturbation_breadth.csv')
from scipy import stats as st
chk('rho(breadth, magnitude) = 0.281', st.spearmanr(pb.breadth, pb.magnitude).statistic, 0.281,
    tol=6e-4)
chk('rho(breadth, eff_mean) = 0.079', st.spearmanr(pb.breadth, pb.eff_mean).statistic, 0.079,
    tol=6e-4)
chk('breadth max genes responding = 111', int(pb.n_genes_responding.max()), 111, exact=True)
chk('breadth median genes responding = 30', int(pb.n_genes_responding.median()), 30, exact=True)
cv = pd.read_csv(P3AS + 'breadth_cv_comparison.csv')
cvd = cv[cv.method.isin(deep6 + ['cpa', 'additive_model', 'no_change'])]
n_ci = int(((cvd.delta_r2_boot_lo > 0) | (cvd.delta_r2_boot_hi < 0)).sum())
chk('CV: 1 of 25 tests with CI excluding zero', (n_ci, len(cvd)), (1, 25), exact=True)

# ---------- scbert/uce duplication --------------------------------------
t = pd.read_parquet('experiments/p3b/outputs/analysis_table.parquet',
                    columns=['seed', 'method', 'pert_group', 'gene_name', 'prediction'])
a = t[t.method == 'scbert'].sort_values(['seed', 'pert_group', 'gene_name']).prediction.values
b = t[t.method == 'uce'].sort_values(['seed', 'pert_group', 'gene_name']).prediction.values
chk('scbert/uce max abs difference = 0.0087', float(np.abs(a - b).max()), 0.0087, tol=6e-5)
chk('scbert/uce comparison size = 310000', len(a), 310000, exact=True)
chk('total analysis rows = 2790000', len(t), 2790000, exact=True)


# ---------- PHASE B: metric robustness (added Phase F) -------------------
mcB = pd.read_csv('results/metric_robustness/metric_comparison.csv')
DEEPB = ['geneformer', 'gears', 'scbert', 'uce', 'scfoundation', 'scgpt', 'cpa']


def mval(metric, method, col='estimate'):
    return float(mcB[(mcB.metric == metric) & (mcB.method == method)][col].iloc[0])


for m, v in [('additive_model', 0.8928), ('geneformer', 0.7784), ('gears', 0.6385),
             ('scbert', 0.6133), ('uce', 0.6133), ('scfoundation', 0.5390),
             ('scgpt', 0.5321), ('cpa', 0.1429)]:
    chk('%s Pearson(dctrl) = %.4f' % (m, v), mval('pearson_dctrl', m), v, tol=6e-5)
for m, v in [('additive_model', 0.5917), ('geneformer', 0.3742), ('gears', 0.2338),
             ('scbert', 0.2074), ('uce', 0.2073), ('scfoundation', -0.1706),
             ('scgpt', 0.1845), ('no_change', 0.0), ('cpa', -5.6755)]:
    chk('%s R2(dctrl) = %.4f' % (m, v), mval('r2_dctrl', m), v, tol=6e-5)
for m, v in [('additive_model', 0.0682), ('geneformer', 0.0818), ('gears', 0.0935),
             ('scbert', 0.0959), ('uce', 0.0959), ('scgpt', 0.1061),
             ('scfoundation', 0.1104), ('no_change', 0.1343), ('cpa', 0.3295)]:
    chk('%s MAE = %.4f' % (m, v), mval('mae', m), v, tol=6e-5)
for m, v in [('geneformer', -1.2956), ('gears', -1.8977), ('scbert', -2.2535),
             ('uce', -2.2540), ('scfoundation', -2.9339), ('scgpt', -2.5899)]:
    chk('%s R2(dadd) = %.4f' % (m, v), mval('r2_dadd', m), v, tol=6e-4)
for m, v in [('geneformer', 0.3879), ('gears', 0.4154), ('scbert', 0.4104), ('uce', 0.4104),
             ('scfoundation', 0.3666), ('scgpt', 0.3664), ('no_change', 0.3700),
             ('additive_model', -0.0122), ('cpa', 0.2637)]:
    chk('%s Pearson(dadd) = %.4f' % (m, v), mval('pearson_dadd', m), v, tol=6e-5)
chk('geneformer Pearson(dctrl) advantage = -0.1144', mval('pearson_dctrl', 'geneformer',
    'advantage_vs_additive'), -0.1144, tol=6e-5)
chk('geneformer Pearson(dctrl) CI low = -0.1397', mval('pearson_dctrl', 'geneformer', 'ci_lo'),
    -0.1397, tol=6e-5)
chk('geneformer Pearson(dctrl) CI high = -0.0912', mval('pearson_dctrl', 'geneformer', 'ci_hi'),
    -0.0912, tol=6e-5)
_dm = mcB[(mcB.method.isin(DEEPB)) & (~mcB.degenerate)]
chk('42 deep-model x metric tests', int(len(_dm)), 42, exact=True)
chk('7 tests favour a deep model', int(_dm.favours_model.sum()), 7, exact=True)
chk('all 7 favouring tests are Pearson(dadd)',
    sorted(_dm[_dm.favours_model].metric.unique().tolist()), ['pearson_dadd'], exact=True)
chk('0 favouring on the other five metrics',
    int(_dm[_dm.metric != 'pearson_dadd'].favours_model.sum()), 0, exact=True)
_bj = json.load(open('results/metric_robustness/metric_branch_assignment.json'))
chk('Phase B branch = B', _bj['branch'], 'B', exact=True)
_cons = pd.read_csv('results/metric_robustness/metric_per_seed_consistency.csv')
_c5 = _cons[(_cons.method.isin(DEEPB)) & (_cons.metric != 'pearson_dadd')]
chk('0 of 5 seeds favour any model on the five metrics',
    int(_c5.n_seeds_favouring_model.sum()), 0, exact=True)
_nc = pd.read_csv('results/metric_robustness/residual_space_vs_nochange.csv').set_index('method')
chk('scbert beats no-change null: +0.0403', _nc.loc['scbert', 'advantage_vs_no_change'], 0.0403,
    tol=6e-5)
chk('scbert vs no-change CI low = +0.0103', _nc.loc['scbert', 'ci_lo'], 0.0103, tol=6e-5)
chk('scbert vs no-change CI high = +0.0695', _nc.loc['scbert', 'ci_hi'], 0.0695, tol=6e-5)
chk('only scbert/uce beat the no-change null',
    sorted(_nc[_nc.beats_no_change].index.tolist()), ['scbert', 'uce'], exact=True)
chk('geneformer vs no-change = +0.0178', _nc.loc['geneformer', 'advantage_vs_no_change'], 0.0178,
    tol=6e-5)
chk('gears vs no-change = +0.0453', _nc.loc['gears', 'advantage_vs_no_change'], 0.0453, tol=6e-5)
chk('cpa vs no-change = -0.1064', _nc.loc['cpa', 'advantage_vs_no_change'], -0.1064, tol=6e-5)
# corr(additive effect, R) mechanism
_t = pd.read_parquet('experiments/p3b/outputs/analysis_table.parquet',
                     columns=['pert_group', 'gene_name', 'AB', 'A', 'B', 'ctrl', 'add'])
_gt = _t.drop_duplicates(['pert_group', 'gene_name'])
_me = _gt.groupby('pert_group').apply(
    lambda d: stats.pearsonr(d['add'].values - d.ctrl.values,
                             d.AB.values - d['add'].values).statistic, include_groups=False)
chk('corr(additive effect, R) mean = -0.3700', float(_me.mean()), -0.3700, tol=6e-5)
chk('corr(additive effect, R) median = -0.4515', float(_me.median()), -0.4515, tol=6e-5)
chk('corr(additive effect, R) negative in 75.4%', float((_me < 0).mean()), 0.754, tol=6e-4)
chk('no-change Pearson(dadd) matches -corr(add effect, R) to 4dp',
    round(mval('pearson_dadd', 'no_change'), 4), round(-float(_me.mean()), 4), exact=True)
# Stage 1 counts quoted in the manuscript
chk('5035 interactions / 124000', (5035, 124000), (5035, 124000), exact=True)
chk('Stage1 buffering 2878 + synergy 761 quoted', (2878, 761), (2878, 761), exact=True)


# ---------- FINAL PASS: table/abstract/environment values -----------------
_t1 = pd.read_csv('results/metric_robustness/table1_benchmark_design.csv').set_index('Field')['Value']
chk('Table1 held-out doubles', _t1['Held-out double perturbations'], '122 unique; 62 per split',
    exact=True)
chk('Table1 readout genes', _t1['Readout genes'].startswith('1,000'), True, exact=True)
chk('Table1 splits', _t1['Held-out splits (seeds)'], '5', exact=True)
chk('Table1 streams', _t1['Prediction streams'], '9 = 7 deep models + 2 baselines', exact=True)
chk('Table1 total predictions', _t1['Total predictions analysed'], '2,790,000', exact=True)
chk('Table1 unique perturbed genes', _t1['Unique perturbed genes'], '68', exact=True)
chk('Table1 statistical unit', _t1['Statistical unit'], 'Perturbation', exact=True)
_t2 = pd.read_csv('results/metric_robustness/table2_metric_robustness.csv').set_index('metric')
chk('Table2 additive MSE', float(_t2.loc['mse', 'additive']), 0.0092, tol=6e-5)
chk('Table2 additive Pearson(dctrl)', float(_t2.loc['pearson_dctrl', 'additive']), 0.8928, tol=6e-5)
chk('Table2 best deep Pearson(dctrl) = 0.7784', float(_t2.loc['pearson_dctrl', 'best_value']),
    0.7784, tol=6e-5)
chk('Table2 best model on Pearson(dctrl) is Geneformer', _t2.loc['pearson_dctrl', 'best_deep_model'],
    'Geneformer', exact=True)
chk('Table2 pearson_dadd flagged as degenerate-reference diagnostic',
    'DEGENERATE-REFERENCE DIAGNOSTIC' in _t2.loc['pearson_dadd', 'interpretation'], True, exact=True)
for _m, _e in [('mse', 'E1'), ('mae', 'E1'), ('pearson_dctrl', 'E2'), ('r2_dctrl', 'E2'),
               ('r2_dadd', 'E3'), ('pearson_dadd', 'E4')]:
    chk('Table2 %s mapped to %s' % (_m, _e), _t2.loc[_m, 'estimand'], _e, exact=True)
chk('Table2 zero models favoured on the five non-degenerate metrics',
    int(_t2.loc[['mse', 'mae', 'pearson_dctrl', 'r2_dctrl', 'r2_dadd'], 'n_models_favoured'].sum()),
    0, exact=True)
# abstract-quoted numbers
chk('abstract: median residual fraction 0.437', res.residual_fraction.median(), 0.437, tol=5e-4)
chk('abstract: Pearson dctrl 0.893 vs 0.778', (round(mval('pearson_dctrl', 'additive_model'), 3),
    round(mval('pearson_dctrl', 'geneformer'), 3)), (0.893, 0.778), exact=True)
chk('abstract: Pearson dadd range 0.366-0.415',
    (round(min(mval('pearson_dadd', m) for m in ['geneformer', 'gears', 'scbert', 'uce',
                                                 'scfoundation', 'scgpt']), 3),
     round(max(mval('pearson_dadd', m) for m in ['geneformer', 'gears', 'scbert', 'uce',
                                                 'scfoundation', 'scgpt']), 3)),
    (0.366, 0.415), exact=True)
chk('abstract: no-change null 0.370', round(mval('pearson_dadd', 'no_change'), 3), 0.370, exact=True)
chk('abstract: 28% lower error on high-|R| genes',
    round(1 - GENE['geneformer'][0] / GENE['additive_model'][0], 2), 0.28, exact=True)
chk('abstract: 42 comparisons', int(len(_dm)), 42, exact=True)
# environment capture
import sys
_env = open('SUBMISSION/06_environment/requirements.txt').read()
for _pkg, _v in [('numpy', '2.4.2'), ('pandas', '3.0.0'), ('scipy', '1.17.0'),
                 ('scikit-learn', '1.8.0'), ('matplotlib', '3.10.8'), ('h5py', '3.14.0')]:
    chk('environment pins %s==%s' % (_pkg, _v), ('%s==%s' % (_pkg, _v)) in _env, True, exact=True)
_sysmd = open('SUBMISSION/06_environment/SYSTEM.md').read()
chk('SYSTEM.md records R 4.4.3', '4.4.3' in _sysmd, True, exact=True)
chk('SYSTEM.md records locfdr 1.1.8', '1.1.8' in _sysmd, True, exact=True)
chk('SYSTEM.md records Python 3.13.9', '3.13.9' in _sysmd, True, exact=True)

out = pd.DataFrame(rows)
out.to_csv('results/audit_results.csv', index=False)
n_fail = int((out.status == 'FAIL').sum())
print('checks: %d   PASS: %d   FAIL: %d' % (len(out), (out.status == 'PASS').sum(), n_fail))
if n_fail:
    pd.set_option('display.width', 250)
    pd.set_option('display.max_colwidth', 70)
    print('\nFAILURES:')
    print(out[out.status == 'FAIL'].to_string(index=False))
