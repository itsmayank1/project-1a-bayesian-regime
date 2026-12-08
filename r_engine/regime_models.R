# Project 1A: R Regime Detection, Changepoint, Conformal & Cross-Validation Engine (Deliverable 3)
# Strictly Private and Confidential · Zetheta Algorithms Private Limited · CIN: U62012MH2023PTC410415

suppressPackageStartupMessages({
  library(depmixS4)
  library(MSwM)
  library(changepoint)
  library(PerformanceAnalytics)
})

# 1. Load Indian Market Data exported by Python pipeline
data_path <- "data/raw/indian_market_panel.csv"
if (!file.exists(data_path)) {
  stop("Run Python data ingestion first to generate data/raw/indian_market_panel.csv")
}

df <- read.csv(data_path, stringsAsFactors = FALSE)
df$Date <- as.Date(df$Date)
returns <- na.omit(df$NiftyReturn)
dates_ret <- df$Date[!is.na(df$NiftyReturn)]

# 2. 5-State Gaussian HMM via depmixS4 (Section A3.6)
set.seed(42)
hmm_df <- data.frame(returns = returns)
mod_hmm <- depmix(returns ~ 1, family = gaussian(), nstates = 5, data = hmm_df)
fit_hmm <- fit(mod_hmm, verbose = FALSE)
post_hmm <- posterior(fit_hmm)

# Order states by mean return ascending: Risk-Off (1) -> Risk-On (5)
state_means <- sapply(1:5, function(s) mean(returns[post_hmm$state == s], na.rm = TRUE))
ord <- order(state_means)
prob_cols <- paste0("S", ord)
ordered_probs <- as.matrix(post_hmm[, prob_cols])
colnames(ordered_probs) <- c("Risk-Off", "Post-Shock", "Transitional", "Late-Cycle", "Risk-On")

# 3. Markov-Switching Mean-Variance Regression via MSwM (Section A3.6)
mod_lm <- lm(returns ~ 1)
msm_fit <- msmFit(mod_lm, k = 3, sw = c(TRUE, TRUE), control = list(parallelization = FALSE))
msm_probs <- msm_fit@Fit@smoProb[-1, ]

# 4. Changepoint Detection (PELT Mean+Variance) via changepoint
cpt_fit <- cpt.meanvar(returns, method = "PELT", penalty = "BIC")
cp_indices <- cpts(cpt_fit)
cp_dates <- dates_ret[cp_indices]

# 5. Split-Conformal Calibration over R HMM probabilities
n <- nrow(ordered_probs)
cal_idx <- 1:floor(0.7 * n)
test_idx <- (floor(0.7 * n) + 1):n
y_pseudo <- max.col(ordered_probs) # ordered regime index 1..5
cal_scores <- 1.0 - ordered_probs[cbind(cal_idx, y_pseudo[cal_idx])]
alpha <- 0.10
q_hat <- quantile(cal_scores, probs = ceiling((length(cal_idx) + 1) * (1 - alpha)) / length(cal_idx), type = 1)
conformal_cov <- mean(ordered_probs[cbind(test_idx, y_pseudo[test_idx])] >= (1.0 - q_hat))

# 6. Historical & Parametric VaR / ES cross-check via PerformanceAnalytics
var_95 <- as.numeric(VaR(returns, p = 0.95, method = "historical"))
es_95  <- as.numeric(ES(returns, p = 0.95, method = "historical"))

# 7. Export R outputs for Python-vs-R reconciliation
out_df <- data.frame(Date = dates_ret, ordered_probs)
write.csv(out_df, "data/processed/r_hmm_probs.csv", row.names = FALSE)

summary_df <- data.frame(
  metric = c("r_hmm_loglik", "r_hmm_bic", "r_conformal_qhat", "r_conformal_cov", "r_var_95", "r_es_95", "r_n_changepoints"),
  value  = c(as.numeric(logLik(fit_hmm)), BIC(fit_hmm), as.numeric(q_hat), conformal_cov, var_95, es_95, length(cp_indices))
)
write.csv(summary_df, "data/processed/r_validation_summary.csv", row.names = FALSE)
cat("R regime engine completed successfully.\n")
