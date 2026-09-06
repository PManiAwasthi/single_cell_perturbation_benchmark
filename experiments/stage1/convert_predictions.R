# =============================================================================
# TASK 3 — Convert the archived Ahlmann-Eltze double-perturbation predictions
# into a neutral, Python-readable long format.
#
# Every transformation below is copied from
#   notebooks/double_perturbation_analysis.Rmd
# with the source line numbers noted. Nothing is invented.
#
#   L23-29   parameters -> long (id, name, train, perturbation)
#   L35-48   res: perturbation normalisation on "[+_]", join splits, drop lpm
#   L88-91   baselines = ground_truth ctrl profile per (dataset, seed)
#   L94-97   no_change method = the ctrl profile
#   L103-109 expr_rank from ground_truth ctrl, descending, ties="first"
#   L391-397 ground_truth_df: AB / A / B / ctrl wide + error
#   L636-655 inter_pred_dat: held-out doubles, top-1000 genes, ref=additive_model
#
# Memory strategy: subset to the top-1000 readout genes BEFORE unnesting.
# =============================================================================
suppressPackageStartupMessages({
  library(dplyr); library(tidyr); library(purrr); library(stringr); library(tibble)
})

OUT <- "data/ahlmann_eltze"
dir.create(OUT, showWarnings = FALSE, recursive = TRUE)

cat("[1/8] reading RDS ...\n"); flush.console()
pred_raw <- readRDS("double_perturbation_results_predictions.RDS")
par_raw  <- readRDS("double_perturbation_results_parameters.RDS")

# ---- parameters -> long (Rmd L24-29) ---------------------------------------
parameters <- par_raw %>%
  map(\(p) tibble(id = p$id, name = p$name,
                  parameters = as_tibble(p$parameters),
                  train = names(p$test_train_labels),
                  perturbation = p$test_train_labels)) %>%
  bind_rows() %>% unnest(perturbation) %>% unpack(parameters)
cat("    parameters rows:", nrow(parameters), "\n")

# ---- flatten predictions, keeping the list-column ---------------------------
meta <- tibble(
  id    = vapply(pred_raw, \(e) e$id, character(1)),
  name  = vapply(pred_raw, \(e) e$name, character(1))
) %>%
  separate(name, sep = "-", into = c("dataset_name", "seed", "method"),
           convert = TRUE, remove = FALSE)
cat("    elements:", nrow(meta), " methods:", paste(sort(unique(meta$method)), collapse=", "), "\n")

# canonical perturbation label, exactly Rmd L36-42
canon <- function(x) {
  sp <- str_split(x, pattern = "[+_]", n = 2)
  vapply(sp, function(p) {
    if (all(p == "ctrl" | p == "")) "ctrl"
    else if (length(p) == 2) paste0(p, collapse = "+")
    else paste0(c(p, "ctrl"), collapse = "+")
  }, character(1))
}

# ---- expr_rank from ground_truth ctrl (Rmd L103-109) ------------------------
cat("[2/8] expression ranks from ground_truth ctrl ...\n"); flush.console()
gt_idx <- which(meta$method == "ground_truth")
rank_list <- list()
for (i in gt_idx) {
  e <- pred_raw[[i]]; s <- meta$seed[i]
  cp <- canon(e$perturbation)
  j <- which(cp == "ctrl")[1]
  v <- e$prediction[[j]]
  rank_list[[as.character(s)]] <- tibble(
    seed = s, gene_name = names(v), observed = as.numeric(v)) %>%
    mutate(expr_rank = rank(desc(observed), ties = "first")) %>%
    dplyr::select(seed, gene_name, expr_rank)
}
expr_rank_df <- bind_rows(rank_list)
top1000 <- expr_rank_df %>% filter(expr_rank <= 1000)
cat("    genes total:", nrow(expr_rank_df)/length(gt_idx),
    " top1000 per seed:", nrow(top1000)/length(gt_idx), "\n")
# are the top-1000 sets identical across seeds?
sets <- split(top1000$gene_name, top1000$seed)
cat("    top-1000 identical across seeds:",
    all(vapply(sets[-1], function(s) setequal(s, sets[[1]]), logical(1))), "\n")

# ---- long extraction, restricted to top-1000 genes --------------------------
cat("[3/8] extracting long predictions (top-1000 genes only) ...\n"); flush.console()
extract_long <- function(i, keep_perts = NULL) {
  e <- pred_raw[[i]]; s <- meta$seed[i]
  genes_keep <- sets[[as.character(s)]]
  cp <- canon(e$perturbation)
  keep_i <- if (is.null(keep_perts)) seq_along(cp) else which(cp %in% keep_perts)
  if (!length(keep_i)) return(NULL)
  out <- vector("list", length(keep_i))
  for (k in seq_along(keep_i)) {
    j <- keep_i[k]; v <- e$prediction[[j]]
    v <- v[genes_keep]                      # explicit name-based subset, no reordering by position
    out[[k]] <- tibble(perturbation = cp[j], gene_name = genes_keep,
                       prediction = as.numeric(v))
  }
  bind_rows(out) %>% mutate(id = e$id, dataset_name = meta$dataset_name[i],
                            seed = s, method = meta$method[i], .before = 1)
}

# ground_truth: keep ALL perturbations (needed for A, B, ctrl and labels)
gt_long <- bind_rows(lapply(gt_idx, extract_long))
cat("    ground_truth rows:", nrow(gt_long), "\n")

# ---- attach split labels, drop unmatched (Rmd L43-44) -----------------------
gt_long <- gt_long %>%
  left_join(parameters %>% dplyr::select(id, name, perturbation, train),
            by = c("id", "perturbation")) %>%
  filter(!is.na(train))
cat("    ground_truth rows after split join:", nrow(gt_long), "\n")

# held-out doubles per seed (test + val)
heldout <- gt_long %>%
  filter(train %in% c("test", "val")) %>%
  distinct(seed, perturbation) %>%
  filter(str_detect(perturbation, "\\+"), !str_detect(perturbation, "ctrl"))
cat("    held-out doubles per seed:\n"); print(table(heldout$seed))

# other methods: held-out doubles only
cat("[4/8] extracting model predictions on held-out doubles ...\n"); flush.console()
other_idx <- which(meta$method != "ground_truth")
mod_long <- bind_rows(lapply(other_idx, function(i) {
  s <- meta$seed[i]
  kp <- heldout$perturbation[heldout$seed == s]
  extract_long(i, keep_perts = kp)
}))
cat("    model rows:", nrow(mod_long), "\n")

# ---- no_change baseline (Rmd L88-97) ----------------------------------------
cat("[5/8] building no_change baseline ...\n"); flush.console()
ctrl_profile <- gt_long %>% filter(perturbation == "ctrl") %>%
  dplyr::select(seed, gene_name, baseline = prediction)
no_change <- heldout %>%
  left_join(ctrl_profile, by = "seed", relationship = "many-to-many") %>%
  mutate(id = NA_character_, dataset_name = "norman_from_scfoundation",
         method = "no_change") %>%
  dplyr::rename(prediction = baseline) %>%
  dplyr::select(id, dataset_name, seed, method, perturbation, gene_name, prediction)
cat("    no_change rows:", nrow(no_change), "\n")

mod_long <- bind_rows(mod_long %>% dplyr::select(-any_of("train")), no_change)

# ---- ground_truth_df: AB / A / B / ctrl (Rmd L382-397) ----------------------
cat("[6/8] building AB/A/B/ctrl ground-truth table ...\n"); flush.console()
doubles_all <- gt_long %>% distinct(perturbation) %>%
  filter(str_detect(perturbation, "\\+"), !str_detect(perturbation, "ctrl")) %>% pull()
cat("    total double perturbations:", length(doubles_all), "\n")

gt_wide <- map_dfr(doubles_all, function(pg) {
  parts <- str_split(pg, "\\+", n = 2)[[1]]
  a <- paste0(sort(c(parts[1], "ctrl"), method = "radix"), collapse = "+")
  b <- paste0(sort(c(parts[2], "ctrl"), method = "radix"), collapse = "+")
  # single labels are stored as "GENE+ctrl"
  a <- paste0(parts[1], "+ctrl"); b <- paste0(parts[2], "+ctrl")
  sub <- gt_long %>% filter(perturbation %in% c(pg, a, b, "ctrl"))
  if (!all(c(pg, a, b, "ctrl") %in% unique(sub$perturbation))) return(NULL)
  sub %>%
    mutate(lab = case_when(perturbation == pg ~ "AB", perturbation == a ~ "A",
                           perturbation == b ~ "B", TRUE ~ "ctrl")) %>%
    dplyr::select(seed, gene_name, lab, prediction) %>%
    pivot_wider(id_cols = c(seed, gene_name), names_from = lab, values_from = prediction) %>%
    mutate(pert_group = pg, .before = 1)
})
gt_wide <- gt_wide %>% mutate(error = AB - (A + B - ctrl))
cat("    ground_truth_df rows:", nrow(gt_wide),
    " perturbations:", n_distinct(gt_wide$pert_group), " seeds:", n_distinct(gt_wide$seed), "\n")

# ---- thresholds: locfdr on seed-1 (Rmd L409-427) ----------------------------
cat("[7/8] locfdr thresholds (seed 1) ...\n"); flush.console()
filter_gt_df <- gt_wide %>% filter(seed == 1)
set.seed(1)
lf <- locfdr::locfdr(filter_gt_df$error, nulltype = 1)
upper_thres <- tibble(deviation = filter_gt_df$error, fdr = lf$fdr) %>%
  filter(deviation > 0) %>% slice_min(abs(fdr - 0.05), with_ties = FALSE) %>% pull(deviation)
lower_thres <- tibble(deviation = filter_gt_df$error, fdr = lf$fdr) %>%
  filter(deviation < 0) %>% slice_min(abs(fdr - 0.05), with_ties = FALSE) %>% pull(deviation)
n_int <- sum(filter_gt_df$error > upper_thres | filter_gt_df$error < lower_thres)
cat(sprintf("    upper=%.7f lower=%.7f  interactions=%d / %d\n",
            upper_thres, lower_thres, n_int, nrow(filter_gt_df)))

# ---- write outputs ----------------------------------------------------------
cat("[8/8] writing outputs ...\n"); flush.console()
gz <- function(p) gzfile(p, "w")

con <- gz(file.path(OUT, "ground_truth_wide.tsv.gz"))
write.table(gt_wide, con, sep = "\t", row.names = FALSE, quote = FALSE); close(con)

con <- gz(file.path(OUT, "model_predictions_heldout.tsv.gz"))
write.table(mod_long, con, sep = "\t", row.names = FALSE, quote = FALSE); close(con)

con <- gz(file.path(OUT, "split_labels.tsv.gz"))
write.table(parameters %>% mutate(perturbation_canon = canon(perturbation)),
            con, sep = "\t", row.names = FALSE, quote = FALSE); close(con)

con <- gz(file.path(OUT, "expr_rank.tsv.gz"))
write.table(top1000, con, sep = "\t", row.names = FALSE, quote = FALSE); close(con)

writeLines(sprintf('{
  "source_rds": "double_perturbation_results_predictions.RDS",
  "source_md5": "8d37871d0a442f721e2c3c7d22efffbe",
  "zenodo": "10.5281/zenodo.16092690",
  "r_version": "%s",
  "locfdr_version": "%s",
  "n_elements": %d,
  "methods": "%s",
  "seeds": "%s",
  "n_genes_total": %d,
  "readout_genes": 1000,
  "readout_gene_rule": "expr_rank <= 1000 from ground_truth ctrl, descending, ties=first",
  "gene_subset_method": "name-based indexing (no positional reordering)",
  "perturbation_canonicalisation": "str_split on [+_], n=2; bare single -> GENE+ctrl; ctrl -> ctrl",
  "n_double_perturbations": %d,
  "upper_thres": %.10f,
  "lower_thres": %.10f,
  "n_interactions_seed1": %d,
  "n_obs_seed1": %d,
  "gt_wide_rows": %d,
  "model_rows": %d
}', R.version.string, as.character(packageVersion("locfdr")),
   length(pred_raw), paste(sort(unique(meta$method)), collapse=","),
   paste(sort(unique(meta$seed)), collapse=","),
   nrow(expr_rank_df)/length(gt_idx), length(doubles_all),
   upper_thres, lower_thres, n_int, nrow(filter_gt_df),
   nrow(gt_wide), nrow(mod_long)),
   file.path(OUT, "conversion_manifest.json"))

cat("DONE\n")
