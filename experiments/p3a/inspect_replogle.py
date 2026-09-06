"""Inspect the Replogle K562 essential h5ad with raw h5py (no anndata installed).

Produces download_manifest.json + dataset_manifest.json, and answers the two
questions P3-A actually needs from this dataset:
  1. is target-gene knockdown efficiency computable here?  (it is not in Ahlmann-Eltze)
  2. does transcriptome-wide efficiency track target-knockdown efficiency?
     -> validates (or refutes) the proxy used in the main P3-A analysis
"""
import json, os, hashlib, time
import numpy as np, h5py
from scipy import sparse, stats

OUT = 'experiments/p3a/outputs'
ZIP = 'data/replogle/replogle_k562_essential.zip'
H5 = 'data/replogle/replogle_k562_essential/perturb_processed.h5ad'
os.makedirs(OUT, exist_ok=True)
t0 = time.time()


def p(*a):
    print(*a, flush=True)


def read_str(g):
    """Decode a h5ad string array / categorical group into a numpy object array."""
    if isinstance(g, h5py.Group):  # categorical
        cats = np.array([c.decode() if isinstance(c, bytes) else c for c in g['categories'][:]])
        return cats[g['codes'][:]]
    v = g[:]
    return np.array([x.decode() if isinstance(x, bytes) else x for x in v])


f = h5py.File(H5, 'r')
p('top-level:', list(f.keys()))
p('X:', f['X'] if not isinstance(f['X'], h5py.Group) else dict(f['X'].attrs), list(f['X'].keys()) if isinstance(f['X'], h5py.Group) else '')
p('obs cols:', list(f['obs'].keys()))
p('var cols:', list(f['var'].keys()))
p('uns:', list(f['uns'].keys()) if 'uns' in f else None)

obs_cols = [k for k in f['obs'].keys() if k != '__categories']
var_cols = [k for k in f['var'].keys() if k != '__categories']

# ---- var / gene identifiers
var = {}
for k in var_cols:
    try:
        var[k] = read_str(f['var'][k])
    except Exception:
        var[k] = f['var'][k][:]
idx_key = f['var'].attrs.get('_index', 'index')
idx_key = idx_key.decode() if isinstance(idx_key, bytes) else idx_key
gene_index = read_str(f['var'][idx_key])
p('n_genes:', len(gene_index), 'example:', gene_index[:5])
for k, v in var.items():
    p('  var[%s]: %s' % (k, v[:3]))

# ---- obs
obs = {}
for k in obs_cols:
    try:
        obs[k] = read_str(f['obs'][k])
    except Exception:
        obs[k] = f['obs'][k][:]
oidx_key = f['obs'].attrs.get('_index', 'index')
oidx_key = oidx_key.decode() if isinstance(oidx_key, bytes) else oidx_key
n_cells = len(read_str(f['obs'][oidx_key]))
p('n_cells:', n_cells)
for k, v in obs.items():
    u = np.unique(v)
    p('  obs[%s]: n_unique=%d ex=%s' % (k, len(u), u[:5]))

cond = obs['condition']
conditions, counts = np.unique(cond, return_counts=True)
ctrl_label = 'ctrl'
p('n_conditions:', len(conditions), 'ctrl cells:', int(counts[conditions == ctrl_label].sum()))
p('cells/pert: min=%d med=%d max=%d' % (counts.min(), int(np.median(counts)), counts.max()))

# gene symbols for matching targets
sym = var.get('gene_name', gene_index)
sym_set = set(map(str, sym))
targets = sorted({c for c in conditions if c != ctrl_label})
tgt_genes = sorted({g for c in targets for g in str(c).split('+') if g != 'ctrl'})
present = [g for g in tgt_genes if g in sym_set]
p('n_perturbations: %d  unique target genes: %d  present in var: %d (%.1f%%)'
  % (len(targets), len(tgt_genes), len(present), 100 * len(present) / len(tgt_genes)))

# ---- load X (sparse CSR) and compute pseudobulk means per condition
g = f['X']
if isinstance(g, h5py.Group):
    X = sparse.csr_matrix((g['data'][:], g['indices'][:], g['indptr'][:]),
                          shape=tuple(f['X'].attrs['shape']))
else:
    X = sparse.csr_matrix(g[:])
p('X shape', X.shape, 'nnz', X.nnz, 'dtype', X.dtype, 'max', float(X.data.max()))

order = np.argsort(cond, kind='stable')
cond_sorted = cond[order]
bounds = np.r_[0, np.flatnonzero(cond_sorted[1:] != cond_sorted[:-1]) + 1, len(cond_sorted)]
means, labels, ncells = [], [], []
for i in range(len(bounds) - 1):
    sl = order[bounds[i]:bounds[i + 1]]
    means.append(np.asarray(X[sl].mean(axis=0)).ravel())
    labels.append(cond_sorted[bounds[i]])
    ncells.append(len(sl))
means = np.vstack(means)
labels = np.array(labels)
ncells = np.array(ncells)
ctrl_mu = means[labels == ctrl_label][0]
p('pseudobulk matrix', means.shape)

sym_pos = {str(s): i for i, s in enumerate(sym)}
rows = []
for lab, mu, nc in zip(labels, means, ncells):
    if lab == ctrl_label:
        continue
    d = mu - ctrl_mu
    tg = [x for x in str(lab).split('+') if x != 'ctrl']
    ti = [sym_pos[x] for x in tg if x in sym_pos]
    rows.append(dict(
        condition=str(lab), n_cells=int(nc),
        target_computable=len(ti) == len(tg),
        target_logfc=float(np.mean([d[i] for i in ti])) if ti else np.nan,
        target_ctrl_expr=float(np.mean([ctrl_mu[i] for i in ti])) if ti else np.nan,
        efficiency_transcriptome=float(np.sqrt(np.mean(d ** 2))),
        frac_genes_shifted=float(np.mean(np.abs(d) > 2 * stats.median_abs_deviation(d, scale='normal')))))

import pandas as pd
rep = pd.DataFrame(rows)
rep.to_csv(OUT + '/replogle_perturbation_efficiency.csv', index=False)
ok = rep[rep.target_computable & np.isfinite(rep.target_logfc)]
p('computable target efficiency: %d/%d' % (len(ok), len(rep)))
p('target_logfc: mean=%.4f median=%.4f frac<0=%.3f' %
  (ok.target_logfc.mean(), ok.target_logfc.median(), float((ok.target_logfc < 0).mean())))

# THE proxy-validation number
r_s = stats.spearmanr(-ok.target_logfc, ok.efficiency_transcriptome)
r_p = stats.pearsonr(-ok.target_logfc, ok.efficiency_transcriptome)
p('PROXY CHECK  knockdown (-target_logfc) vs transcriptome-wide efficiency: '
  'spearman=%.4f (p=%.3g)  pearson=%.4f' % (r_s.statistic, r_s.pvalue, r_p.statistic))
r_frac = stats.spearmanr(-ok.target_logfc, ok.frac_genes_shifted)
p('           knockdown vs frac_genes_shifted: spearman=%.4f (p=%.3g)' % (r_frac.statistic, r_frac.pvalue))

json.dump(dict(
    source='Harvard Dataverse datafile 7458695 (GEARS distribution)',
    url='https://dataverse.harvard.edu/api/access/datafile/7458695',
    filename='replogle_k562_essential.zip',
    downloaded_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(os.path.getmtime(ZIP))),
    size_bytes=os.path.getsize(ZIP),
    md5=hashlib.md5(open(ZIP, 'rb').read()).hexdigest(),
    md5_reference='none published by Dataverse for this datafile; recorded for reproducibility only',
    archive_members=[dict(name='replogle_k562_essential/perturb_processed.h5ad', size_bytes=2898717719)],
    integrity='zip opened and fully extracted without error; h5ad parsed with h5py',
    scope='ONLY the K562 essential subset was downloaded; no other Replogle or GEARS dataset',
), open(OUT + '/download_manifest.json', 'w'), indent=2)

json.dump(dict(
    dataset='replogle_k562_essential (GEARS perturb_processed.h5ad)',
    n_cells=int(n_cells), n_genes=int(len(gene_index)),
    n_conditions=int(len(conditions)), n_perturbations=int(len(targets)),
    control_label=ctrl_label, n_control_cells=int(counts[conditions == ctrl_label].sum()),
    cells_per_perturbation=dict(min=int(counts.min()), median=float(np.median(counts)),
                                mean=float(counts.mean()), max=int(counts.max())),
    obs_columns=obs_cols, var_columns=var_cols,
    gene_identifier_columns={k: [str(x) for x in v[:3]] for k, v in var.items() if v.dtype == object},
    replicate_information='none — no batch/replicate/guide column present' if not any(
        c in obs_cols for c in ['batch', 'replicate', 'guide_id', 'gem_group']) else 'see obs_columns',
    target_gene_in_var=dict(n_target_genes=len(tgt_genes), n_present=len(present),
                            fraction=round(len(present) / len(tgt_genes), 4)),
    model_predictions_available=False,
    model_predictions_note=('No archived model predictions exist for this dataset in the project. '
                            'The P3-A primary experiment therefore runs in the Ahlmann-Eltze '
                            'coordinate system, where 10 methods x 5 seeds of archived predictions '
                            'exist. This dataset is used to validate the efficiency measure itself.'),
    matrix=dict(shape=list(X.shape), nnz=int(X.nnz), dtype=str(X.dtype),
                looks_log_normalised=bool(X.data.max() < 20)),
    proxy_validation=dict(
        knockdown_vs_transcriptome_efficiency_spearman=float(r_s.statistic),
        p_value=float(r_s.pvalue),
        knockdown_vs_frac_genes_shifted_spearman=float(r_frac.statistic),
        n_perturbations=int(len(ok))),
    elapsed_s=round(time.time() - t0, 1),
), open(OUT + '/dataset_manifest.json', 'w'), indent=2)
p('done %.1fs' % (time.time() - t0))
