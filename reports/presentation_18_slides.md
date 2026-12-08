---
title: "Project 1A: Bayesian Regime Detection Engine for Equity Direction Forecasting"
subtitle: "Kotak Mahindra Asset Management Company Limited — Multi-Asset Solutions"
author: "Mayank Upadhayay | ZeTheta WorkBridge Program (493561A)"
footer: "Strictly Private and Confidential · Zetheta Algorithms Private Limited · CIN: U62012MH2023PTC410415"
---

# Slide 1: Title & Executive Mandate
- **Project 1A (493561A):** Bayesian Regime Detection Engine for Equity Direction Forecasting
- **Role:** Financial Data Analyst — Multi-Asset Solutions Desk, Kotak Mahindra AMC
- **Core Philosophy:** *Direction over price. Calibrated probability over point forecast. A documented ensemble of complementary models over a single black box.*

---

# Slide 2: Indian Mutual Fund Structural Context
- Indian MF AUM crossed **₹70 lakh crore** (2025), with monthly SIP inflows exceeding **₹26,000 crore**.
- **DIIs** (mutual funds & insurers) have displaced FPIs as the primary marginal price-setter.
- **Active vs. Passive:** SPIVA India shows alpha compression in large-cap schemes; SEBI TER caps demand defensible process.
- **Regulatory Mandate:** SEBI Scheme Categorisation (2017), Risk-O-Meter (2021), Stress Testing (2024), AI/ML Explainability.

---

# Slide 3: Why Price Prediction Fails at Mutual Fund Horizons
1. **Signal-to-Noise Collapse:** 1Y equity variance is dominated by unpredictable macro shocks.
2. **Non-Stationarity:** Feature-return relationships invert across regimes (2017–20 growth vs. 2018–19 mid-cap drawdown vs. 2020 COVID).
3. **Honest-Uncertainty Problem:** Point forecasts ("Nifty +12%") are untestable in real time and erode IC credibility.
- **Solution:** Discriminate between **5 ordered latent regimes** (`Risk-Off`, `Post-Shock`, `Transitional`, `Late-Cycle`, `Risk-On`) with calibrated uncertainty.

---

# Slide 4: 5-State Indian Equity Regime Taxonomy
| Regime | Market Signature | Typical Indicators |
| :--- | :--- | :--- |
| **Risk-Off** | Acute drawdown, deleveraging | Nifty < 200-DMA, India VIX > 22, FPI outflows, INR depreciation |
| **Post-Shock** | Volatility decay, base-building | VIX decaying, oversold breadth recovering, credit spreads compressing |
| **Transitional** | Conflicting signals, boundary state | Mixed breadth, VIX 14–22, high epistemic uncertainty |
| **Late-Cycle** | Narrow leadership, stretched valuation | Nifty > 200-DMA, narrow breadth, mid-cap divergence |
| **Risk-On** | Broad rally, earnings expansion | Nifty 50-DMA > 200-DMA, VIX < 14, breadth > 70% |

---

# Slide 5: Point-in-Time (PIT) Data & Feature Engineering (35+ Features)
- **NSE Calendar Alignment:** Master NSE trading calendar; global series (`US10Y`, `DXY`, `Brent`, `GlobalVIX`) forward-filled ≤ 3 sessions; **zero ffill on returns**.
- **PIT Availability Lags:** Macro prints (+1d), FII/DII flows (+1d), AMFI SIP totals (+5d).
- **Feature Pillars:** Returns/Trend/Vol, India VIX z-score, NSE Breadth, Cap-Segmented (`mid_vs_large_21d`, `small_vs_large_21d`), Flow Divergence (`absorption_ratio`), **TDA Persistent Homology ($H_0, H_1$)**, and **SectorGCN Graph Embeddings**.

---

# Slide 6: Frequentist & Bayesian Hidden Markov Models
- **Frequentist HMM (`hmmlearn`):** 3-, 5-, and 7-state Gaussian HMM comparison via BIC.
- **Duration Audit:** Kolmogorov-Smirnov test of decoded regime durations vs. geometric null (motivating HSMM / sticky priors).
- **Marginalized Bayesian HMM (`PyMC` NUTS):**
  - Forward-algorithm log-likelihood in `pytensor.scan` marginalizes discrete states.
  - Sticky Dirichlet transition prior ($\alpha_{\text{diag}}=8.0, \alpha_{\text{off}}=1.0$) + ordered emission means.
  - Full $\hat{R}$, ESS, and divergence diagnostics + 95% credible intervals on smoothed probabilities.

---

# Slide 7: Multivariate Bayesian Regime-Switching VAR (RS-VAR)
- **Why Multivariate:** Single-feature HMMs miss cross-asset decoupling (e.g., 2013 Taper Tantrum INR/FII stress; 2018 IL&FS credit spread spike).
- **Specification:** $y_t = c_{s_t} + A_{s_t} y_{t-1} + \epsilon_t, \quad \epsilon_t \sim \mathcal{N}(0, \Sigma_{s_t})$ over returns, vol, breadth, FII, DII, INR, and 10Y Gilt.
- **Outputs:** Regime-conditional covariance matrices $\Sigma_k$ and Cholesky Impulse Response Functions (1-s.d. FII outflow shock propagation by regime).

---

# Slide 8: Bayesian Deep Learning & Uncertainty Decomposition
- **Three Complementary Architectures:** MC Dropout ($p=0.3$), Mean-Field Variational BNN (KL-regularized), and Deep Ensemble ($M=6$–$10$).
- **Epistemic vs. Aleatoric Split:**
  - **Epistemic:** Ensemble disagreement std (reducible with more data; spikes at regime boundaries).
  - **Aleatoric:** Expected per-member predictive entropy (irreducible market noise).
- **Explainability:** KernelSHAP local attributions + global Permutation Importance on Ranked Probability Score (RPS).

---

# Slide 9: Time-Series Foundation Models (Dual-Model Integration)
- **Model 1 — Amazon Chronos (`chronos-t5-tiny`):** Tokenized rolling 252-day return windows -> pooled latent embeddings + MC-Dropout Bayesian head.
- **Model 2 — Patch-Transformer (TimesFM/Moirai-style):** Scale-invariant 16-day patch encoder + multi-horizon quantile features + Bayesian head.
- **Diagnostics:** Linear probing (regime separation & realized-vol $R^2$) and sample-efficiency curves (20% / 50% / 100% training data).

---

# Slide 10: Ensembling & Proper Scoring Rules
- **Why Accuracy Misleads:** Arg-max discards confidence calibration and rewards always-Risk-On predictions.
- **Proper Scoring Rules:** Log Loss, Brier Score (+ Murphy Reliability-Resolution-Uncertainty decomposition), and **Ranked Probability Score (RPS)** for ordered states.
- **Simplex Combination:** 50% Bayesian Model Averaging (BMA) + 50% Constrained Time-Aware Stacking (`SLSQP` minimizing OOF cross-entropy).
- **Skill Gate:** Every member & ensemble benchmarked against **Climatology** and **Persistence** baselines.

---

# Slide 11: Conformal Prediction & Calibration Guarantees
- **Split-Conformal & Adaptive Prediction Sets (APS):** Finite-sample marginal coverage $\ge 1 - \alpha$ ($90\%$ target).
- **Mondrian Conformal:** Class-conditional thresholds ensuring coverage *within each regime* (including rare Risk-Off).
- **Online Adaptive Conformal Inference (ACI):** Updates $\alpha_t \leftarrow \alpha_t + \gamma(\alpha_{\text{target}} - \text{err}_t)$ online to track coverage under distribution shift.
- **Diagnostics:** Expected Calibration Error (ECE) and Reliability Diagrams.

---

# Slide 12: Two-Speed Sequential & Online Architecture
- **Nightly Batch (~02:00 IST):** Refits Bayesian HMM & RS-VAR, updates stacking weights, recalibrates conformal quantiles.
- **Intraday / EOD Online Loop:**
  - **Bootstrap Particle Filter:** 2,000–5,000 particles with systematic resampling tracks $P(s_t \mid y_{1:t})$ in milliseconds.
  - **BOCPD (Adams & MacKay 2007):** Normal-Gamma run-length posterior detects abrupt discontinuities (2018 IL&FS, 2020 COVID).
- **Model-Health Gates:** Online/batch TV reconciliation gap ($\le 0.15$), feature PSI ($\le 0.25$), and 30d coverage trigger.

---

# Slide 13: Regime-Aware Portfolio Overlay & Backtest (2019–2024)
- **Long-Only Mutual Fund Overlay:** Equity weight $\in [65\%, 98\%]$, cash buffer in TREPS/T-bills.
- **Risk Controls:** Hysteresis bands (0.60 enter / 0.40 exit), conviction scaling ($\text{conviction} = 1 - \text{normalized conformal width}$), 1.5% no-trade band, 10 bps transaction cost, and 5-day pre-event damping.
- **Overfitting Controls:** Walk-forward evaluation, **Deflated Sharpe Ratio (DSR)**, and **Probability of Backtest Overfitting (PBO)**.

---

# Slide 14: Historical Indian Crisis Replay (Part C Case Studies)
- **2013 Taper Tantrum:** INR (55→68) & FII outflows detected via cross-asset RS-VAR features.
- **2017–18 Mid-Cap Correction:** Narrow breadth & mid-cap valuation z-score flagged Late-Cycle before large-cap drawdown.
- **2018 IL&FS Credit Shock:** Credit spread & small-cap divergence caught acute Risk-Off masked by Nifty 50.
- **2020 COVID Crash:** Composite 4-channel crash alert + BOCPD fired in early March; calibrated overlay cut drawdown sharply.
- **2024 Election Verdict:** Calendar-aware conviction halving + conformal widening prevented panic selling.

---

# Slide 15: Regime-Conditioned Monte Carlo & IC Artefact
- **Regime-Conditioned MC:** Simulates 5,000 1-year paths conditioned on current posterior regime probabilities and transition matrix.
- **Output:** Conditional statements for the Investment Committee (median 1Y return, $P(\text{neg return})$, 95% VaR & CVaR).
- **Audit Lineage:** Every daily call emits the JSON Output Contract with SHA-256 data snapshot hash, model versions, and SHAP rationale.

---

# Slide 16: Cross-Language Validation (Python vs. R)
- **R Engine (`r_engine/regime_models.R`):**
  - `depmixS4` 5-state Gaussian HMM
  - `MSwM` 3-regime Markov-Switching mean-variance regression
  - `changepoint::cpt.meanvar` (PELT) & `PerformanceAnalytics` Historical VaR/ES
- **Reconciliation (`cross_validate_python_r.py`):** Automated L1 probability divergence, regime agreement, and VaR/ES cross-check.

---

# Slide 17: Gamification Concept — Regime Lab
- **9-Level Campaign Mode:** From *Indicator Novice* (Nifty/VIX/breadth) → *Bayesian Sceptic* (PyMC) → *Foundation Practitioner* → *Regulator's Choice* (SEBI audit).
- **1,000-Point Rubric:** Regime Accuracy (200), Calibration Quality (200), Bayesian Rigour (200), Architecture & Ensembling (150), Allocation Logic (100), Audit Defensibility (100), Speed & Reporting (50).
- **Stress Test & Coach Modes:** Live replay of 2008/2013/2018/2020/2024 crises with CIO persona feedback.

---

# Slide 18: Governance, SEBI Readiness & Next Steps
- **SEBI Alignment:** Feeds directly into monthly Risk-O-Meter, mid/small-cap liquidity stress tests, and explainable AI/ML audit trails.
- **Production Deployment:** FastAPI `/regime/score` and `/regime/health` contract + immutable Model Registry.
- **Repository Handover:** Private GitHub repository ready for Day 15 ownership transfer to `@ZethetaIntern`.
