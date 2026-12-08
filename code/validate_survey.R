# Independent check of the main Cox models with the R survey package,
# and test of proportional hazards (interaction with follow-up beyond 48 months).
# Usage: Rscript code/validate_survey.R results/analysis_data_for_R.csv
# (the file is written by code/run_analysis.py)

suppressMessages({library(survey); library(survival)})
args <- commandArgs(trailingOnly = TRUE)
f <- if (length(args) > 0) args[1] else "results/analysis_data_for_R.csv"
d <- read.csv(f)
d <- d[d$W > 0, ]                                    # examined participants carry the design
des <- svydesign(ids = ~SDMVPSU, strata = ~SDMVSTRA, weights = ~W, nest = TRUE, data = d)
sub <- subset(des, dom == 1)
dfree <- degf(des)
cov <- "age+female+r_nhb+r_hisp+r_oth+e_lt+e_gt+p_low+p_high+p_miss+bmi+s_former+s_current+pa+dm+cvd_hx+cancer+weakness"

cat("Hazard ratios (95% CI, t distribution with", dfree, "df)\n")
for (ev in c("dead", "cvdeath")) for (x in c("a110", "a120", "r10", "rw")) {
  m <- svycoxph(as.formula(paste0("Surv(time,", ev, ")~", x, "+", cov)), design = sub, method = "breslow")
  b <- coef(m)[1]; se <- sqrt(diag(vcov(m)))[1]; tq <- qt(0.975, dfree)
  cat(sprintf("%-8s %-5s HR %.2f (%.2f-%.2f)  SE(log HR) %.4f\n", ev, x, exp(b), exp(b - tq * se), exp(b + tq * se), se))
}

cat("\nProportional hazards: exposure x (follow-up > 48 months), all-cause mortality\n")
dd <- d[d$dom == 1, ]
ds <- survSplit(Surv(time, dead) ~ ., data = dd, cut = 48, episode = "per", zero = -1)
ds$late <- as.integer(ds$per == 2)
nd <- d[d$dom == 0, ]; nd$tstart <- -1; nd$late <- 0; nd$per <- 1
keep <- intersect(names(ds), names(nd))
des2 <- svydesign(ids = ~SDMVPSU, strata = ~SDMVSTRA, weights = ~W, nest = TRUE, data = rbind(ds[, keep], nd[, keep]))
sub2 <- subset(des2, dom == 1)
for (x in c("a110", "a120", "rw", "weakness", "dm")) {
  m <- svycoxph(as.formula(paste0("Surv(tstart,time,dead)~", x, "+", x, ":late+", cov)), design = sub2, method = "breslow")
  co <- summary(m)$coefficients; r <- grep(":late", rownames(co))
  cat(sprintf("%-9s ratio of HRs (late/early) %.2f, p = %.3f\n", x, exp(co[r, 1]), co[r, ncol(co)]))
}
cat("\nsurvey", as.character(packageVersion("survey")), "| survival", as.character(packageVersion("survival")), "|", R.version.string, "\n")
