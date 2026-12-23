#!/usr/bin/env Rscript
# Detection models fitted in R: mixed-effects logistic regression with a subject random intercept
# (lme4) and Firth regression with profile-likelihood intervals (logistf).
# Usage: Rscript detection_glmm.R [results folder]   (default: MIRTO_RESULTS)
# Input: lesions.csv from lesions.py. Output: detection_models_r.csv.
args <- commandArgs(TRUE)
dir <- if (length(args)) args[1] else Sys.getenv("MIRTO_RESULTS")
if (identical(args, "--help") || dir == "") {
  cat("Usage: Rscript detection_glmm.R <results folder>\n"); quit(status = 0)
}
suppressMessages({library(lme4); library(logistf)})
d <- read.csv(file.path(dir, "lesions.csv"))
d <- d[d$budget == 20 & d$stratum != "subfloor", ]
rows <- list()
for (m in unique(d$method)) {
  x <- d[d$method == m, ]
  terms <- c("log10_volume", "t2_contrast", "oedema_fraction", "centroid_z_rel")
  terms <- terms[sapply(terms, function(t) all(is.finite(x[[t]])) && sd(x[[t]]) > 0)]
  for (t in terms) x[[t]] <- as.numeric(scale(x[[t]]))
  rhs <- paste(terms, collapse = " + ")
  fit <- glmer(as.formula(paste("hit ~", rhs, "+ (1 | subject)")), family = binomial, data = x,
               control = glmerControl(optimizer = "bobyqa"), nAGQ = 1)
  ci <- tryCatch(confint(fit, parm = "beta_", method = "profile"),
                 error = function(e) confint(fit, parm = "beta_", method = "Wald"))
  note <- paste(fit@optinfo$conv$lme4$messages, collapse = " | ")
  firth <- logistf(as.formula(paste("hit ~", rhs)), data = x, pl = TRUE)
  for (t in terms) {
    rows[[length(rows) + 1]] <- data.frame(method = m, model = "GLMM, lme4 (Laplace)", term = t,
      log_odds_per_sd = unname(fixef(fit)[t]), lo = ci[t, 1], hi = ci[t, 2], note = note)
    rows[[length(rows) + 1]] <- data.frame(method = m, model = "Firth, profile likelihood", term = t,
      log_odds_per_sd = unname(coef(firth)[t]), lo = unname(firth$ci.lower[t]), hi = unname(firth$ci.upper[t]), note = "")
  }
}
write.csv(do.call(rbind, rows), file.path(dir, "detection_models_r.csv"), row.names = FALSE)
