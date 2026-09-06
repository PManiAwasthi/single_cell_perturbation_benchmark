# Inspect double_perturbation_results_predictions.RDS. Read-only.
cat("reading 1.6 GB RDS ...\n"); flush.console()
r <- readRDS("double_perturbation_results_predictions.RDS")
cat("CLASS:", paste(class(r), collapse=", "), " LENGTH:", length(r), "\n")
nm <- names(r)
cat("NAMES:", if (is.null(nm)) "<unnamed>" else paste(utils::head(nm, 6), collapse=" | "), "\n\n")

cat("--- str(top, max.level=2) ---\n")
str(r, max.level = 2, list.len = 6, vec.len = 5)

e1 <- r[[1]]
cat("\n--- ELEMENT 1 ---\n")
cat("class:", paste(class(e1), collapse="/"), " length:", length(e1), "\n")
cat("names:", paste(utils::head(names(e1), 20), collapse=", "), "\n")
str(e1, max.level = 3, list.len = 12, vec.len = 6)

# If it is a data.frame-like, show head and dims
if (is.data.frame(e1)) {
  cat("\nDIM:", paste(dim(e1), collapse=" x "), "\n")
  print(utils::head(e1, 5))
  cat("\ncolumn classes:\n"); print(sapply(e1, function(x) paste(class(x), collapse="/")))
}

# probe deeper: if element has a 'prediction' field
if (!is.null(e1$prediction)) {
  p <- e1$prediction
  cat("\n--- e1$prediction ---\n")
  cat("class:", paste(class(p), collapse="/"), " length:", length(p), "\n")
  if (!is.null(dim(p))) cat("dim:", paste(dim(p), collapse=" x "), "\n")
  str(p, max.level = 2, list.len = 8, vec.len = 6)
}

cat("\nDONE\n")
