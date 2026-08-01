#==============================================================================
# did_toolkit.R — run the modern DiD estimators on YOUR panel.
#
# Companion to the didlab Python package. The logic mirrors the reference
# implementation in ../didlab/, which is verified to machine precision against
# known truth; this file wires the same ideas to the canonical R packages.
#
# !! NOT EXECUTED IN THE ENVIRONMENT WHERE IT WAS WRITTEN !!
# No R installation was available. The implicit-weight diagnostic in section 6
# is a direct transcription of an identity verified in Python and JavaScript;
# the rest is standard package syntax. Section 0 self-tests the pipeline on
# simulated data with a known effect — run that before trusting real results.
#
# Expected columns: id, time, y, gvar (0 = never treated), treat
#==============================================================================

## dependencies (run once)
# install.packages(c("did", "fixest", "didimputation", "bacondecomp",
#                    "HonestDiD", "data.table", "ggplot2"))

suppressPackageStartupMessages({
  library(data.table)
  library(fixest)
})

SELFTEST <- TRUE

#==============================================================================
# 0. SELF-TEST — simulate a panel with a KNOWN effect
#==============================================================================
if (SELFTEST) {
  set.seed(20260726)
  N <- 300L; TT <- 10L
  units <- data.table(
    id   = seq_len(N),
    u_i  = rnorm(N),
    gvar = sample(c(3L, 5L, 7L, 0L), N, replace = TRUE, prob = c(.3, .3, .2, .2))
  )
  lam <- data.table(time = seq_len(TT), l_t = rnorm(TT))
  dt <- CJ(id = units$id, time = seq_len(TT))
  dt <- merge(merge(dt, units, by = "id"), lam, by = "time")
  dt[, treat := as.integer(gvar > 0 & time >= gvar)]
  # TRUE effect grows with time since treatment: exactly what breaks TWFE
  dt[, tau := fifelse(treat == 1L, 1 + 0.8 * (time - gvar), 0)]
  dt[, y := u_i + l_t + tau + rnorm(.N)]
  TRUE_ATT <- dt[treat == 1L, mean(tau)]
  cat(sprintf("\nSELF-TEST: true ATT = %.3f  (effects grow 0.8 per period)\n", TRUE_ATT))
} else {
  dt <- as.data.table(readRDS("your_panel.rds"))
  setnames(dt, c("unitid", "year", "outcome", "first_treat"), c("id", "time", "y", "gvar"))
  dt[, treat := as.integer(gvar > 0 & time >= gvar)]
  TRUE_ATT <- NA_real_
}

setorder(dt, id, time)

#==============================================================================
# 1. Static TWFE — the estimator that breaks
#==============================================================================
cat("\n== 1. Static TWFE ==\n")
m_twfe <- feols(y ~ treat | id + time, data = dt, cluster = ~id)
print(summary(m_twfe))
B_TWFE <- coef(m_twfe)[["treat"]]

#==============================================================================
# 2. Event studies — naive TWFE vs Sun-Abraham
#==============================================================================
cat("\n== 2. Event study: naive TWFE vs Sun-Abraham ==\n")
dt[, rel := fifelse(gvar > 0, time - gvar, NA_integer_)]
dt[, rel_b := pmax(pmin(rel, 8L), -6L)]
dt[, cohort := fifelse(gvar > 0, gvar, 10000L)]   # sunab wants never-treated coded high

m_es_naive <- feols(y ~ i(rel_b, ref = c(-1, NA)) | id + time, data = dt, cluster = ~id)
m_es_sa    <- feols(y ~ sunab(cohort, time) | id + time, data = dt, cluster = ~id)
print(summary(m_es_sa, agg = "att"))
# iplot(list(m_es_naive, m_es_sa)); legend("topleft", c("naive TWFE","Sun-Abraham"), col=1:2, pch=20)

#==============================================================================
# 3. Heterogeneity-robust estimators
#==============================================================================
cat("\n== 3a. Callaway-Sant'Anna ==\n")
if (requireNamespace("did", quietly = TRUE)) {
  cs <- did::att_gt(yname = "y", tname = "time", idname = "id", gname = "gvar",
                    data = as.data.frame(dt), control_group = "nevertreated",
                    est_method = "dr", bstrap = TRUE, cband = FALSE)
  print(did::aggte(cs, type = "simple"))
  # dynamic path: print(did::aggte(cs, type = "dynamic"))
  # WITH COVARIATES (conditional parallel trends):
  #   did::att_gt(..., xformla = ~ x1 + x2, est_method = "dr")
  # est_method: "dr" doubly robust, "ipw" inverse propensity, "reg" outcome regression.
  # Doubly robust is consistent if EITHER model is right — prefer it.
} else cat("  package 'did' not installed\n")

cat("\n== 3b. Borusyak-Jaravel-Spiess imputation ==\n")
if (requireNamespace("didimputation", quietly = TRUE)) {
  bjs <- didimputation::did_imputation(data = as.data.frame(dt), yname = "y",
                                       gname = "gvar", tname = "time", idname = "id")
  print(bjs)
} else cat("  package 'didimputation' not installed\n")

cat("\n== 3c. Wooldridge ETWFE (saturated interactions) ==\n")
m_etwfe <- feols(y ~ i(gvar, i.time, ref = 0) | id + time, data = dt[gvar > 0 | gvar == 0],
                 cluster = ~id, notes = FALSE)

#==============================================================================
# 4. Non-absorbing treatment — only if treatment can switch OFF
#==============================================================================
# DIDmultiplegtDYN::did_multiplegt_dyn(df, "y", "id", "time", "treat",
#                                      effects = 5, placebo = 3, cluster = "id")

#==============================================================================
# 5. Goodman-Bacon decomposition
#==============================================================================
cat("\n== 5. Goodman-Bacon decomposition ==\n")
if (requireNamespace("bacondecomp", quietly = TRUE)) {
  bd <- bacondecomp::bacon(y ~ treat, data = as.data.frame(dt),
                           id_var = "id", time_var = "time")
  print(bd)
  cat("  'Later vs Always Treated' is the contaminated comparison.\n")
} else cat("  package 'bacondecomp' not installed\n")

#==============================================================================
# 6. Implicit weights — no package dependency
#
#    Under y_it = a_i + l_t + tau_it * D_it the TWFE estimand is exactly
#        beta = sum_treated( w_it * tau_it ),  w = Dtilde * D / sum(Dtilde^2)
#    and sum(w) = 1. Negative weights mark cells the regression SUBTRACTS.
#    Verified to 1e-12 in the Python suite. If the sum below is not 1, the panel
#    is probably unbalanced or `treat` is not what you think it is.
#==============================================================================
cat("\n== 6. Implicit TWFE weights ==\n")
dt[, Dtilde := resid(feols(treat ~ 1 | id + time, data = dt))]
SS <- dt[, sum(Dtilde^2)]
dt[, w := Dtilde * treat / SS]
cat(sprintf("  sum of weights on treated cells = %.12f   (must be 1)\n", dt[treat == 1L, sum(w)]))
n_neg <- dt[treat == 1L & w < 0, .N]
cat(sprintf("  treated cells with NEGATIVE weight = %d of %d (%.1f%%)\n",
            n_neg, dt[treat == 1L, .N], 100 * n_neg / dt[treat == 1L, .N]))
cat(sprintf("  negative weight mass = %.4f\n", dt[treat == 1L & w < 0, sum(w)]))

#==============================================================================
# 7. Honest DiD — how large a violation would overturn the result?
#==============================================================================
cat("\n== 7. Honest DiD sensitivity ==\n")
if (requireNamespace("HonestDiD", quietly = TRUE)) {
  b  <- coef(m_es_naive)
  V  <- vcov(m_es_naive)
  pre <- grep("rel_b::-", names(b))
  post <- grep("rel_b::(0|[1-8])$", names(b))
  if (length(pre) >= 2 && length(post) >= 1) {
    sens <- HonestDiD::createSensitivityResults_relativeMagnitudes(
      betahat = b, sigma = V,
      numPrePeriods = length(pre), numPostPeriods = length(post),
      Mbarvec = seq(0, 2, by = 0.25))
    print(sens)
    cat("  The smallest Mbar whose interval contains 0 is the breakdown value.\n")
  }
} else cat("  package 'HonestDiD' not installed\n")

#==============================================================================
# 8. Verdict
#==============================================================================
if (SELFTEST) {
  cat(sprintf("\n%s\nTRUE ATT = %.3f\nTWFE     = %.3f   <- biased when effects grow\n%s\n",
              strrep("-", 70), TRUE_ATT, B_TWFE, strrep("-", 70)))
  cat("Compare against the CS and BJS output above; those should land near the\n")
  cat("true ATT. If TWFE is close too, your design has little heterogeneity -\n")
  cat("which is itself worth knowing.\n")
}
