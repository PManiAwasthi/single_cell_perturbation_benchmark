# Reference Audit — final

**Method.** Every reference was resolved against the **Crossref REST API**, which serves
publisher-deposited metadata. Where no DOI was known in advance, the reference was found by
bibliographic search and the matching record then retrieved by DOI. Raw API responses are preserved
in `provenance/reference_crossref_raw.json`; the retained records are in
`provenance/reference_final_metadata.json`. Script: `audits/verify_references.py`.

**No bibliographic field was inferred, guessed, or copied from a search-engine summary.** Where
Crossref and an earlier search summary disagreed, Crossref was taken as authoritative and the
discrepancy is recorded below.

---

## Audit table

| # | Reference (short) | DOI | Metadata verified? | Verification source |
|---|---|---|---|---|
| 1 | Ahlmann-Eltze C, Huber W, Anders S — primary benchmark | 10.1038/s41592-025-02772-6 | ✅ authors, title, journal, vol, issue, pages, year | Crossref (publisher: Springer Nature) |
| 2 | Wei Z et al. — generalizable-prediction benchmark | 10.1038/s41592-025-02980-0 | ✅ 20 authors, title, journal, vol, issue, pages, year | Crossref |
| 3 | Miller HE et al. — metric-calibration analysis | 10.1101/2025.10.20.683304 | ✅ 6 authors, title, year, preprint server | Crossref (bioRxiv deposit) |
| 4 | Phillips PC — epistasis review | 10.1038/nrg2452 | ✅ author, title, journal, vol, issue, pages, year | Crossref |
| 5 | Norman TM et al. — CRISPRa combinatorial screen | 10.1126/science.aax4438 | ✅ 8 authors, title, journal, vol, issue, pages, year | Crossref (publisher: AAAS) |
| 6 | Theodoris CV et al. — Geneformer | 10.1038/s41586-023-06139-9 | ✅ 11 authors, title, journal, vol, issue, pages, year | Crossref |
| 7 | Cui H et al. — scGPT | 10.1038/s41592-024-02201-0 | ✅ 7 authors, title, journal, vol, issue, pages, year | Crossref |
| 8 | Hao M et al. — scFoundation | 10.1038/s41592-024-02305-7 | ✅ 10 authors, title, journal, vol, issue, pages, year | Crossref |
| 9 | Roohani Y, Huang K, Leskovec J — GEARS | 10.1038/s41587-023-01905-6 | ✅ 3 authors, title, journal, vol, issue, pages, year | Crossref |
| 10 | Lotfollahi M et al. — CPA | 10.15252/msb.202211517 | ✅ 19 authors, title, journal, vol, issue, article no., year | Crossref (article number, no page range) |
| 11 | Yang F et al. — scBERT | 10.1038/s42256-022-00534-z | ✅ 8 authors, title, journal, vol, issue, pages, year | Crossref |
| 12 | Rosen Y et al. — UCE | 10.1038/s41586-026-10689-z | ⚠️ verified **except** one blank author slot in the Crossref record | Crossref — **see note A** |
| 13 | Replogle JM et al. — genome-scale Perturb-seq | 10.1016/j.cell.2022.05.013 | ✅ 17 authors, title, journal, vol, issue, pages, year | Crossref (publisher: Elsevier) |
| 14 | Efron B — large-scale simultaneous hypothesis testing | 10.1198/016214504000000089 | ⚠️ verified; **title differs from the commonly cited form** | Crossref — **see note B** |
| 15 | Benjamini Y, Hochberg Y — FDR control | 10.1111/j.2517-6161.1995.tb02031.x | ✅ authors, title, journal, vol, issue, pages, year | Crossref |
| D1 | Prediction archive (dataset) | Zenodo record 16092690 | ✅ record identifier and **both file md5s verified against the deposited files** | Local checksum verification |
| D2 | Replogle K562 essential subset (dataset) | Harvard Dataverse datafile 7458695 | ✅ identifier, byte size, md5 recorded at download | Local checksum — **note C** |
| S1 | `locfdr` R package, version 1.1.8 | — | ✅ version confirmed from the execution environment | `packageVersion("locfdr")` |

**Summary: 13 fully verified ✅ · 2 verified with a documented caveat ⚠️ · 0 unverified.**
(Previously 2 verified, 7 partial, 8 unverified.)

---

## Notes requiring your decision

**Note A — reference 12 (UCE).** Crossref lists 7 author entries, one of which is **blank** in the
deposited record (position 5, between "Samotorčan L" and "Quake SR"). This is characteristic of a
consortium or collective author deposited without a name field. **Action: check the published author
list on the journal page and insert the missing entity name before submission.** I have not guessed
it.

Note also that UCE now has a **peer-reviewed journal version** (Nature 2026;656(8126):183-191).
The archived predictions we analyse predate it. I have cited the journal version as the method
reference, which is standard; if you prefer to cite the preprint the models were released with, that
DOI is 10.1101/2023.11.28.568918.

**Note B — reference 14 (Efron).** Crossref records the title as **"Large-Scale Simultaneous
Hypothesis Testing"**; the article is frequently cited with the subtitle *"...: The Choice of a Null
Hypothesis"*. The reference list uses the Crossref-deposited title. **Confirm against the journal
page** and adjust if the published title carries the subtitle.

**Note C — dataset D2.** Harvard Dataverse publishes no checksum for datafile 7458695. The md5 given
is the one computed at download and is recorded for reproducibility only — it is **not** a match
against a publisher-declared value, and the reference list says so.

---

## Corrections Crossref forced

Four errors would have shipped had earlier search-engine summaries been trusted:

| Reference | Earlier summary said | Crossref (authoritative) |
|---|---|---|
| 2 — Wei et al. | Nature Methods **2025** | Nature Methods **2026;23(2):451-464** |
| 7 — scGPT | pages 1470–**1479** | pages 1470–**1480** |
| 9 — GEARS | **2023** | **2024**;42(6):927-935 |
| 12 — UCE | preprint only | **peer-reviewed Nature 2026** version exists |

This is why the verification was run against publisher-deposited metadata rather than search results.

---

## Citation–claim audit

| Manuscript claim | Ref | Supports? | Note |
|---|---|---|---|
| Single-cell CRISPR screens measure transcriptome-wide responses including combinations | 5, 13 | **DIRECT** | — |
| Deep models have been proposed for this task | 6–12 | **DIRECT** | Cited as the models evaluated, never for performance claims |
| A recent benchmark reported simple baselines competitive with or superior to deep models | **1** | **DIRECT** | That paper's own conclusion |
| A subsequent analysis argued this reflects metric miscalibration | **3** | **DIRECT** | Full text read |
| …and reported models surpassing baselines under alternative metrics | **3** | **DIRECT** | — |
| …while reporting the additive baseline difficult to surpass on Norman | **3** | **DIRECT** | Must be quoted accurately; this is the corroborating citation |
| Broader benchmarking landscape | **2** | **CONTEXT ONLY** | No specific finding attributed to it |
| R is the classical deviation-from-additivity interaction score | **4** | **DIRECT** | Concept, not our definition |
| Benchmark coordinate system, splits, readout genes | 1, D1 | **DIRECT** | — |
| Additive baseline definition | 1, 3 | **DIRECT** | Both define it identically |
| Interaction classification and local-FDR thresholds | 1, 14, S1 | **DIRECT** | — |
| Efficiency proxy-check dataset | 13, D2 | **DIRECT** | — |
| Benjamini–Hochberg correction | **15** | **DIRECT** | — |
| Any generalization claim | — | — | **None made.** No citation implies one |

No claim is uncited; no citation is used to support a claim its source does not make.

---

## Reference-quality checklist

| Requirement | Status |
|---|---|
| Every reference cited in the manuscript | PASS |
| Every reference exists | PASS — all 15 resolved via Crossref |
| Correct authors | PASS (⚠️ ref 12 has one blank slot in the deposited record — note A) |
| Correct title | PASS (⚠️ ref 14 — note B) |
| Correct journal | PASS |
| Correct year | PASS |
| Correct volume / pages | PASS — including the article number for ref 10 |
| DOI verified | PASS — all 15 |
| Datasets have persistent identifiers | PASS |
| Primary source preferred over secondary | PASS — journal versions cited over preprints where they exist |
| No invented metadata | **PASS — nothing fabricated** |

**Citation status: PASS**, subject to your confirmation of notes A and B.
