# Mixed logistic model (mục 10). Usage: Rscript mixed_model.R <input.csv> <output.txt> [main|e4]
# E4: delta_norm = |delta| / L0 tolerance of the field (written by ecgmeta.stats.mixed.export_for_r), one unit =
# one tolerance, so fields with different units are not pooled raw.
suppressPackageStartupMessages(library(lme4))
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1])
mode <- ifelse(length(args) >= 3, args[3], "main")
d$metric <- factor(d$metric); d$error_type <- factor(d$error_type); d$realization <- factor(d$realization)
d$ecg_id <- factor(d$ecg_id)
if (mode == "e4") {
  if (!("delta_norm" %in% names(d))) stop("delta_norm missing: export the E4 frame with ecgmeta.stats.mixed.export_for_r")
  d <- d[is.finite(d$delta_norm), ]
  d$crosses_threshold <- as.integer(as.logical(d$crosses_threshold))
  m <- glmer(detected ~ metric + error_type + realization + delta_norm + crosses_threshold + (1 | ecg_id),
             data = d, family = binomial, control = glmerControl(optimizer = "bobyqa"))
} else {
  m <- glmer(detected ~ metric + error_type + realization + (1 | ecg_id),
             data = d, family = binomial, control = glmerControl(optimizer = "bobyqa"))
}
sink(args[2]); print(summary(m)); print(confint(m, method = "Wald")); sink()
