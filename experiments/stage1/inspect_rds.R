# Inspect the archived Ahlmann-Eltze RDS objects. Read-only. No assumptions.
args <- commandArgs(trailingOnly = TRUE)
path <- args[1]
maxlev <- if (length(args) >= 2) as.integer(args[2]) else 3

obj <- readRDS(path)

cat("=========================================================\n")
cat("FILE:", path, "\n")
cat("CLASS:", paste(class(obj), collapse = ", "), "\n")
cat("TYPEOF:", typeof(obj), "\n")
cat("LENGTH:", length(obj), "\n")
if (!is.null(dim(obj))) cat("DIM:", paste(dim(obj), collapse=" x "), "\n")
nm <- names(obj)
cat("NAMES:", if (is.null(nm)) "<unnamed>" else paste(utils::head(nm, 40), collapse=" | "), "\n")
cat("=========================================================\n\n")

cat("--- str(obj, max.level =", maxlev, ") ---\n")
str(obj, max.level = maxlev, list.len = 40, vec.len = 6)

cat("\n\n--- ELEMENT-BY-ELEMENT SUMMARY (top level) ---\n")
n_show <- min(length(obj), 40)
for (i in seq_len(n_show)) {
  el <- obj[[i]]
  label <- if (!is.null(nm)) nm[i] else paste0("[[", i, "]]")
  cat(sprintf("%-28s class=%-14s len=%-8s",
              substr(label, 1, 28),
              paste(class(el), collapse="/"),
              paste(if (!is.null(dim(el))) paste(dim(el), collapse="x") else length(el))))
  if (is.atomic(el) && length(el) > 0) {
    u <- unique(el)
    cat(sprintf(" uniq=%-5d ex: %s", length(u),
                paste(utils::head(as.character(u), 6), collapse=", ")))
  } else if (is.list(el) && length(el) > 0) {
    inner <- names(el)
    cat(sprintf(" inner: %s", paste(utils::head(if (is.null(inner)) "<unnamed>" else inner, 8), collapse=", ")))
  }
  cat("\n")
}
cat("\nDONE\n")
