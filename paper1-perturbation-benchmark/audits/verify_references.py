"""Verify every reference against Crossref (publisher-deposited metadata).

No metadata is inferred. Anything Crossref cannot confirm is reported as UNVERIFIED.
"""
import json, time, urllib.parse, urllib.request

UA = 'refcheck/1.0 (mailto:awasthiprakashmani7@gmail.com)'


def get(url):
    req = urllib.request.Request(url, headers={'User-Agent': UA})
    with urllib.request.urlopen(req, timeout=45) as r:
        return json.load(r)


def by_doi(doi):
    try:
        return get('https://api.crossref.org/works/' + urllib.parse.quote(doi))['message']
    except Exception as e:
        return {'_error': str(e)}


def search(q, rows=5):
    try:
        u = ('https://api.crossref.org/works?rows=%d&query.bibliographic=' % rows
             + urllib.parse.quote(q))
        return get(u)['message']['items']
    except Exception as e:
        return [{'_error': str(e)}]


def fmt(m):
    if not m or '_error' in m:
        return {'error': m.get('_error', 'none') if m else 'none'}
    au = [(a.get('family', ''), a.get('given', '')) for a in m.get('author', [])]
    dp = (m.get('published-print') or m.get('published-online') or m.get('issued') or {})
    yr = dp.get('date-parts', [[None]])[0][0]
    return dict(title=(m.get('title') or [''])[0],
                authors=au, n_authors=len(au),
                container=(m.get('container-title') or [''])[0],
                volume=m.get('volume'), issue=m.get('issue'), page=m.get('page'),
                article_number=m.get('article-number'),
                year=yr, type=m.get('type'), doi=m.get('DOI'))


# (label, known DOI or None, search query)
REFS = [
    ('Ahlmann-Eltze benchmark', '10.1038/s41592-025-02772-6', None),
    ('NatMethods generalizable benchmark', '10.1038/s41592-025-02980-0', None),
    ('Miller rebuttal (bioRxiv)', '10.1101/2025.10.20.683304', None),
    ('Phillips epistasis', None,
     'Epistasis the essential role of gene interactions in the structure and evolution of genetic systems Phillips Nature Reviews Genetics 2008'),
    ('Norman CRISPRa screen', None,
     'Exploring genetic interaction manifolds constructed from rich single-cell phenotypes Norman Science 2019'),
    ('Geneformer', None,
     'Transfer learning enables predictions in network biology Theodoris Nature 2023'),
    ('scGPT', None,
     'scGPT toward building a foundation model for single-cell multi-omics using generative AI Cui Nature Methods 2024'),
    ('scFoundation', None,
     'Large-scale foundation model on single-cell transcriptomics Hao Nature Methods 2024'),
    ('GEARS', None,
     'Predicting transcriptional outcomes of novel multigene perturbations with GEARS Roohani Nature Biotechnology'),
    ('CPA', None,
     'Predicting cellular responses to complex perturbations in high-throughput screens Lotfollahi Molecular Systems Biology 2023'),
    ('scBERT', None,
     'scBERT as a large-scale pretrained deep language model for cell type annotation of single-cell RNA-seq data Yang Nature Machine Intelligence 2022'),
    ('UCE universal cell embeddings', None,
     'Universal cell embeddings a foundation model for cell biology Rosen'),
    ('Replogle Perturb-seq', None,
     'Mapping information-rich genotype-phenotype landscapes with genome-scale Perturb-seq Replogle Cell 2022'),
    ('Efron locfdr / local FDR', None,
     'Efron Large-scale simultaneous hypothesis testing the choice of a null hypothesis Journal of the American Statistical Association 2004'),
    ('Benjamini-Hochberg FDR', None,
     'Controlling the false discovery rate a practical and powerful approach to multiple testing Benjamini Hochberg 1995'),
]

out = {}
for label, doi, q in REFS:
    if doi:
        out[label] = {'mode': 'doi', 'query': doi, 'result': fmt(by_doi(doi))}
    else:
        hits = search(q)
        out[label] = {'mode': 'search', 'query': q,
                      'candidates': [fmt(h) for h in hits[:3]]}
    time.sleep(0.6)

json.dump(out, open('SUBMISSION/reference_crossref_raw.json', 'w'), indent=2)

for label, v in out.items():
    print('\n=== %s ===' % label)
    if v['mode'] == 'doi':
        r = v['result']
        print('  ', json.dumps(r, ensure_ascii=False)[:400])
    else:
        for i, c in enumerate(v['candidates']):
            print('   [%d] %s | %s | %s %s %s | %s | %s'
                  % (i, c.get('title', '')[:80], c.get('container', ''), c.get('volume'),
                     c.get('issue'), c.get('page'), c.get('year'), c.get('doi')))
