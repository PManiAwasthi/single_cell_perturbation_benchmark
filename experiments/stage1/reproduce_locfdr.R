# =============================================================================
# Ahlmann-Eltze hard-gate reference reproduction
#
# Faithful re-execution of the archived interaction procedure from
#   linear_perturbation_prediction-Paper/notebooks/double_perturbation_analysis.Rmd
#
# Input : source_data/suppl-qqplot.xlsx  == the notebook's own `filter_gt_df`
#         (written by the notebook at Rmd line 545; already filtered to
#          seed == 1 and expression rank <= 1000)
#
# NOTHING in this script may be tuned to make the result match.
# =============================================================================

suppressPackageStartupMessages({
  library(readxl)
  library(dplyr)
  library(tibble)
  library(locfdr)
})

args <- commandArgs(trailingOnly = TRUE)
in_path  <- if (length(args) >= 1) args[1] else "../../repos/linear_perturbation_prediction-Paper-main/source_data/suppl-qqplot.xlsx"
out_dir  <- if (length(args) >= 2) args[2] else "output"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

cat("=== ENVIRONMENT ===\n")
cat(R.version.string, "\n")
cat("locfdr:", as.character(packageVersion("locfdr")), "\n")
cat("dplyr :", as.character(packageVersion("dplyr")), "\n")
cat("readxl:", as.character(packageVersion("readxl")), "\n\n")

# ---------------------------------------------------------------- load input
filter_gt_df <- readxl::read_xlsx(in_path)
cat("=== INPUT ===\n")
cat("rows:", nrow(filter_gt_df), "\n")
cat("perturbations:", dplyr::n_distinct(filter_gt_df$pert_group), "\n")
cat("genes:", dplyr::n_distinct(filter_gt_df$gene_name), "\n")
cat("seeds:", paste(sort(unique(filter_gt_df$seed)), collapse = ","), "\n")
cat("rank range:", min(filter_gt_df$rank), "-", max(filter_gt_df$rank), "\n\n")

# ------------------------------------------------- locfdr (Rmd lines 409-417)
# Archived call verbatim, including the seed.
set.seed(1)
locfdr_est <- locfdr::locfdr(filter_gt_df$error, nulltype = 1)

mean_est <- locfdr_est$fp0["mlest", "delta"]
sd_est   <- locfdr_est$fp0["mlest", "sigma"]
p0_est   <- locfdr_est$fp0["mlest", "p0"]

cat("=== LOCFDR EMPIRICAL NULL (nulltype = 1, mlest) ===\n")
cat("delta (mean) :", mean_est, "\n")
cat("sigma (sd)   :", sd_est, "\n")
cat("p0           :", p0_est, "\n")
cat("z.2          :", paste(locfdr_est$z.2, collapse = ", "), "\n\n")

# ------------------------------------------- thresholds (Rmd lines 419-427)
upper_thres <- tibble(deviation = filter_gt_df$error, fdr = locfdr_est$fdr) %>%
  filter(deviation > 0) %>%
  slice_min(abs(fdr - 0.05), with_ties = FALSE) %>%
  pull(deviation)

lower_thres <- tibble(deviation = filter_gt_df$error, fdr = locfdr_est$fdr) %>%
  filter(deviation < 0) %>%
  slice_min(abs(fdr - 0.05), with_ties = FALSE) %>%
  pull(deviation)

cat("=== THRESHOLDS AT FDR 0.05 ===\n")
cat("upper_thres:", upper_thres, "\n")
cat("lower_thres:", lower_thres, "\n\n")

# ------------------------------- interaction count (Rmd line 550-551) -------
# This is the chunk that produces the headline "5,035 interactions" figure.
count_tbl <- filter_gt_df %>%
  count(`error > upper_thres` = error > upper_thres,
        `error < lower_thres` = error < lower_thres)
cat("=== INTERACTION COUNT TABLE (Rmd line 551) ===\n")
print(as.data.frame(count_tbl))

n_interactions <- sum(filter_gt_df$error > upper_thres | filter_gt_df$error < lower_thres)
n_total <- nrow(filter_gt_df)
cat("\nTOTAL INTERACTION CALLS:", n_interactions, "out of", n_total, "\n")
cat("fraction:", n_interactions / n_total, "\n\n")

# --------------------------- 3-class density labels (Rmd lines 499-503) -----
count_labels <- filter_gt_df %>%
  mutate(label = case_when(
    error > upper_thres ~ "synergy",
    error < lower_thres ~ "suppressive",
    .default = "additive"
  )) %>%
  count(label)
cat("=== 3-CLASS LABELS (Rmd lines 499-503) ===\n")
print(as.data.frame(count_labels))
cat("\n")

# ------------------ 5-class archived taxonomy (Rmd lines 560-577) -----------
# NOTE: in the notebook this block runs on `ground_truth_df` (all seeds),
# joined to expr_rank <= 1000. From the shipped xlsx we only have seed == 1,
# so this reproduction is SEED-1 RESTRICTED. Documented, not silently altered.
gene_response_label_df <- filter_gt_df %>%
  mutate(add = (A + B - ctrl)) %>%
  mutate(pert_same_dir = sign(A - ctrl) == sign(B - ctrl) &
                         sign(AB - ctrl) == sign(A - ctrl)) %>%
  mutate(label = case_when(
    pert_same_dir & ctrl < (A+B-ctrl) & AB - (A + B - ctrl) > upper_thres ~ "Synergy",
    pert_same_dir & ctrl > (A+B-ctrl) & AB - (A + B - ctrl) < lower_thres ~ "Synergy",
    pert_same_dir & ctrl < (A+B-ctrl) & AB - (A + B - ctrl) < lower_thres & AB < ctrl ~ "Cryptic",
    pert_same_dir & ctrl > (A+B-ctrl) & AB - (A + B - ctrl) < lower_thres & AB > ctrl ~ "Cryptic",
    pert_same_dir & ctrl < (A+B-ctrl) & AB - (A + B - ctrl) < lower_thres ~ "Buffering",
    pert_same_dir & ctrl > (A+B-ctrl) & AB - (A + B - ctrl) > upper_thres ~ "Buffering",
    AB - (A + B - ctrl) > upper_thres | AB - (A + B - ctrl) < lower_thres ~ "Other",
    .default = "Additive"
  )) %>%
  mutate(label = factor(label, levels = c("Additive", "Other", "Buffering", "Synergy", "Cryptic")))

tax_counts <- gene_response_label_df %>% count(label, .drop = FALSE) %>% mutate(frac = n / sum(n))
cat("=== 5-CLASS ARCHIVED TAXONOMY (Rmd lines 564-576), SEED 1 ===\n")
print(as.data.frame(tax_counts))
cat("\npert_same_dir TRUE:", sum(gene_response_label_df$pert_same_dir), "\n")
cat("non-Additive total:", sum(gene_response_label_df$label != "Additive"), "\n\n")

# --------------------------------------------------------------- persist ----
write.csv(as.data.frame(count_tbl),    file.path(out_dir, "interaction_count_table.csv"), row.names = FALSE)
write.csv(as.data.frame(count_labels), file.path(out_dir, "count_labels_3class.csv"),     row.names = FALSE)
write.csv(as.data.frame(tax_counts),   file.path(out_dir, "taxonomy_5class.csv"),         row.names = FALSE)

# per-row fdr + label export: lets the Python port be validated row-by-row
export <- gene_response_label_df %>%
  mutate(fdr = locfdr_est$fdr) %>%
  select(gene_name, pert_group, seed, AB, A, B, ctrl, error, rank, add, pert_same_dir, fdr, label)
write.csv(export, file.path(out_dir, "per_row_reference.csv"), row.names = FALSE)

summary_json <- sprintf(
'{
  "r_version": "%s",
  "locfdr_version": "%s",
  "nulltype": 1,
  "seed": 1,
  "n_rows": %d,
  "n_perturbations": %d,
  "n_genes": %d,
  "delta_mlest": %.10f,
  "sigma_mlest": %.10f,
  "p0_mlest": %.10f,
  "upper_thres": %.10f,
  "lower_thres": %.10f,
  "n_interactions": %d,
  "n_total": %d,
  "frac_interactions": %.10f,
  "n_synergy_3class": %d,
  "n_suppressive_3class": %d,
  "taxonomy_5class": {"Additive": %d, "Other": %d, "Buffering": %d, "Synergy": %d, "Cryptic": %d},
  "pert_same_dir_true": %d
}',
  R.version.string, as.character(packageVersion("locfdr")),
  nrow(filter_gt_df), dplyr::n_distinct(filter_gt_df$pert_group), dplyr::n_distinct(filter_gt_df$gene_name),
  mean_est, sd_est, p0_est, upper_thres, lower_thres,
  n_interactions, n_total, n_interactions / n_total,
  count_labels$n[count_labels$label == "synergy"],
  count_labels$n[count_labels$label == "suppressive"],
  tax_counts$n[tax_counts$label == "Additive"], tax_counts$n[tax_counts$label == "Other"],
  tax_counts$n[tax_counts$label == "Buffering"], tax_counts$n[tax_counts$label == "Synergy"],
  tax_counts$n[tax_counts$label == "Cryptic"],
  sum(gene_response_label_df$pert_same_dir))
writeLines(summary_json, file.path(out_dir, "locfdr_reference.json"))

cat("=== WROTE ===\n")
cat(file.path(out_dir, "locfdr_reference.json"), "\n")
cat(file.path(out_dir, "per_row_reference.csv"), "\n")
cat("DONE\n")
