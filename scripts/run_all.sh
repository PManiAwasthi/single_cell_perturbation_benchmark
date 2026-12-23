#!/usr/bin/env bash
# Full pipeline, run from the repository root. Assumes the primary archive has been downloaded,
# checksum-verified and converted to data/ahlmann_eltze/ (see data/README.md).
set -euo pipefail

echo "== archive-dependent experiments =="
python experiments/p3b/run_p3b.py
python experiments/p3b/run_p3b_controls.py
python experiments/p5/run_p5.py
python experiments/p3a/run_p3a.py
python experiments/p3a_breadth/run_breadth.py
python experiments/p4_conditional/run_p4.py

echo "== descriptive biology of the residual (Section 3.3) =="
python analysis/biology/residual_biology.py

echo "== robustness: detection intervals, prediction streams, residual concentration =="
python analysis/robustness/detection_streams_concentration.py
python analysis/robustness/retrieval_metrics.py

echo "== metric robustness =="
python src/run_metric_robustness.py

echo "== information sufficiency (Section 3.9) =="
python analysis/sufficiency/matched.py
python analysis/sufficiency/genecontrol.py
python analysis/sufficiency/genecontrol_checks.py
python analysis/sufficiency/equalinfo.py
python analysis/sufficiency/scale_restricted.py
python analysis/sufficiency/c1_modelonly.py
python analysis/sufficiency/consolidate.py
python analysis/sufficiency/attacks.py
python analysis/sufficiency/sensitivity.py

echo "== figures =="
python figures/make_paper_figures.py
python figures/make_figure1_v2.py
python figures/make_supp_metric_fig.py
python figures/make_figure6.py
