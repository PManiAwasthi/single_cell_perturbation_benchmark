#!/usr/bin/env bash
# Full pipeline. Assumes the primary archive has been downloaded, checksum-verified,
# and converted (see README steps 2-5).
set -euo pipefail

echo "== experiments =="
python experiments/p3b/run_p3b.py
python experiments/p3b/run_p3b_controls.py
python experiments/p5/run_p5.py
python experiments/p3a/run_p3a.py
python experiments/p3a_breadth/run_breadth.py
python experiments/p4/run_p4.py

echo "== metric robustness =="
python src/run_metric_robustness.py

echo "== figures =="
python figures/make_paper_figures.py
python figures/make_figure1_v2.py
python figures/make_supp_metric_fig.py

echo "== tables =="
python tables/make_table2_and_supp.py

echo "== consistency audit (expect 306/306 PASS) =="
python audits/audit_numbers.py
