# Data

Primary archives are **referenced, not redistributed**. Download them, verify the checksums, then
run the pipeline.

## Required

| File | Source | Identifier | Size | md5 |
|---|---|---|---|---|
| `double_perturbation_results_predictions.RDS` | Zenodo | record 16092690 | 1.64 GB | `8d37871d0a442f721e2c3c7d22efffbe` |
| `double_perturbation_results_parameters.RDS` | Zenodo | record 16092690 | 6.5 kB | `16a800b188229f8457571a416c35921c` |

## Optional

Needed only for the perturbation-efficiency proxy check (`experiments/p3a/inspect_replogle.py`):

| File | Source | Identifier | Size | md5 |
|---|---|---|---|---|
| `replogle_k562_essential.zip` | Harvard Dataverse | datafile 7458695 | 669,703,049 bytes | `84eed779531de88f83d3eb16a773a261` |

Both Zenodo checksums were verified against the deposited record. The Dataverse checksum was
recorded at download; no publisher checksum is published for that datafile.

## Not included

Two large intermediate `.parquet` files (the 2,790,000-row merged analysis table and its
reliability derivative) are **regenerated** by the pipeline from the downloaded archive and are
omitted to keep the repository small.

All **derived summary tables** that underlie every figure and table are included under
`tables/derived/`, so figures and tables can be regenerated without downloading the primary archive.
