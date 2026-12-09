# Independent check of the main Cox models with the R survey package,
# and tests of proportional hazards (interaction with follow-up beyond 36, 48 and 60 months).
# Usage: Rscript code/validate_survey.R results/analysis_data_for_R.csv
# (the file is written by code/run_analysis.py)
#
# la10 = |log(R/L)| per 0.1 log units; lm10 = mean of log right and log left grip strength per 0.1 log units

suppressMessages({library(survey); library(survival)})
args <- commandArgs(trailingOnly = TRUE)
f <- if (length(args) > 0) args[1] else "results/analysis_data_for_R.csv"
d <- read.csv(f)
d <- d[d$W > 0, ]                                    # examined participants carry the design
des <- svydesign(ids = ~SDMVPSU, strata = ~SDMVSTRA, weights = ~W, nest = TRUE, data = d)
sub <- subset(des, dom == 1)
dfree <- degf(des)
tq <- qt(0.975, dfree)
cov <- "age+female+r_nhb+r_hisp+r_oth+e_lt+e_gt+p_low+p_high+p_miss+bmi+s_former+s_current+pa+dm+cvd_hx+cancer"
models <- list("+ weakness" = c("la10", "weakness"),
               "+ mean strength" = c("la10", "lm10"),
               "+ mean strength + weakness" = c("la10", "lm10", "weakness"))

cat("Hazard ratios for |log(R/L)| per 0.1 (95% CI, t distribution with", dfree, "df)\n")
for (ev in c("dead", "cvdeath")) for (k in names(models)) {
  m <- svycoxph(as.formula(paste0("Surv(time,", ev, ")~", paste(models[[k]], collapse = "+"), "+", cov)),
                design = sub, method = "breslow")
  b <- coef(m)["la10"]; se <- sqrt(diag(vcov(m)))["la10"]
  cat(sprintf("%-8s %-27s HR %.2f (%.2f-%.2f)  SE(log HR) %.4f\n", ev, k, exp(b), exp(b - tq * se), exp(b + tq * se), se))
}

cat("\nProportional hazards: |log(R/L)| x (follow-up beyond the cut point)\n")
dd <- d[d$dom == 1, ]
nd <- d[d$dom == 0, ]
for (ev in c("dead", "cvdeath")) for (cut in c(36, 48, 60)) {
  ds <- survSplit(as.formula(paste0("Surv(time, ", ev, ") ~ .")), data = dd, cut = cut, episode = "per", zero = -1)
  ds$late <- as.integer(ds$per == 2)
  n2 <- nd; n2$tstart <- -1; n2$late <- 0; n2$per <- 1
  keep <- intersect(names(ds), names(n2))
  des2 <- svydesign(ids = ~SDMVPSU, strata = ~SDMVSTRA, weights = ~W, nest = TRUE, data = rbind(ds[, keep], n2[, keep]))
  sub2 <- subset(des2, dom == 1)
  for (k in names(models)[1:2]) {
    m <- svycoxph(as.formula(paste0("Surv(tstart,time,", ev, ")~", paste(models[[k]], collapse = "+"), "+la10:late+", cov)),
                  design = sub2, method = "breslow")
    invisible(capture.output(s <- summary(m)))          # summary() prints the design; keep the output tidy
    co <- s$coefficients; r <- grep("la10:late", rownames(co))
    cat(sprintf("%-8s cut %2d months %-16s ratio of HRs (late/early) %.2f, p = %.3f\n", ev, cut, k, exp(co[r, 1]), co[r, ncol(co)]))
  }
}
cat("\nsurvey", as.character(packageVersion("survey")), "| survival", as.character(packageVersion("survival")), "|", R.version.string, "\n")
