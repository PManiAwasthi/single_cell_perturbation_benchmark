# Deep inspection of parameters + predictions RDS. Read-only.
p <- readRDS("double_perturbation_results_parameters.RDS")

cat("N ELEMENTS:", length(p), "\n\n")

nms <- vapply(p, function(x) x$name, character(1))
cat("--- ALL NAMES ---\n"); print(nms)

# decompose name: dataset-seed-model
parts <- strsplit(nms, "-")
ds    <- vapply(parts, function(x) x[1], character(1))
seed  <- vapply(parts, function(x) x[2], character(1))
model <- vapply(parts, function(x) paste(x[-(1:2)], collapse="-"), character(1))
cat("\n--- DECOMPOSITION ---\n")
cat("datasets :", paste(unique(ds), collapse=", "), "\n")
cat("seeds    :", paste(sort(unique(seed)), collapse=", "), "\n")
cat("models   :", paste(sort(unique(model)), collapse=", "), "\n")
cat("n models :", length(unique(model)), " n seeds:", length(unique(seed)), "\n")
cat("\ncross-tab model x seed:\n"); print(table(model, seed))

cat("\n--- ELEMENT 1 FULL STRUCTURE ---\n")
str(p[[1]], max.level = 3, vec.len = 8)

cat("\n--- test_train_labels of element 1 ---\n")
ttl <- p[[1]]$test_train_labels
cat("names:", paste(names(ttl), collapse=", "), "\n")
for (n in names(ttl)) {
  v <- ttl[[n]]
  cat(sprintf("  %-14s class=%s len=%d  ex: %s\n", n, paste(class(v), collapse="/"),
              length(v), paste(utils::head(as.character(v), 8), collapse=", ")))
}

cat("\n--- parameters of element 1 ---\n")
pr <- p[[1]]$parameters
for (n in names(pr)) {
  v <- pr[[n]]
  cat(sprintf("  %-20s class=%s len=%d : %s\n", n, paste(class(v), collapse="/"),
              length(v), paste(utils::head(as.character(v), 6), collapse=", ")))
}

# how many test perturbations per element, across all
cat("\n--- TEST SET SIZES ACROSS ALL 50 ELEMENTS ---\n")
sizes <- t(vapply(p, function(x) {
  ttl <- x$test_train_labels
  c(vapply(ttl, length, numeric(1)))
}, numeric(length(p[[1]]$test_train_labels))))
colnames(sizes) <- names(p[[1]]$test_train_labels)
print(summary(as.data.frame(sizes)))

cat("\nDONE\n")
