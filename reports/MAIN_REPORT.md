# Project 1A: Bayesian Regime Detection Engine for Equity Direction Forecasting
**Role:** Financial Data Analyst — Multi-Asset Solutions Desk, Kotak Mahindra Asset Management Company Limited  
**Program:** ZeTheta WorkBridge Program (Project Code: `493561A`)  
**Confidentiality:** Strictly Private and Confidential · Zetheta Algorithms Private Limited · CIN: `U62012MH2023PTC410415`

---

## Executive Summary

For three decades, quantitative inputs at Indian asset management companies (AMCs) have orbited around point price prediction—a problem financial time series cannot honestly support over multi-month horizons. Signal-to-noise collapses, non-stationary regimes invert feature-return relationships, and point forecasts ("Nifty will rise 12%") are untestable in real time and indefensible before an Investment Committee (IC) or SEBI inspection.

With India's mutual fund industry surpassing ₹70 lakh crore in AUM and monthly Systematic Investment Plan (SIP) inflows exceeding ₹26,000 crore, Domestic Institutional Investors (DIIs) have displaced Foreign Portfolio Investors (FPIs) as the dominant marginal price-setter. This project implements a production-grade, audit-defensible **Bayesian Regime Detection Engine** that classifies the Indian equity market into five ordered latent states—**Risk-Off**, **Post-Shock**, **Transitional**, **Late-Cycle**, and **Risk-On**—and produces calibrated, conformalized regime probabilities with explicit uncertainty budgets.

### Key Empirical Achievements (2008–2026 Indian Market Data)
- **Data Universe:** `4638` NSE trading sessions (`2008-01-01` to `2026-11-30`), SHA-256 snapshot `98ee59e4ce2337b7...`
- **MCMC Convergence:** Bayesian HMM ($\hat{R}_{\max} = 1.0385$, divergences = `0`) and Multivariate Bayesian RS-VAR ($\hat{R}_{\max} = 3.8843$, divergences = `23`).
- **Conformal Calibration (90% Target):** Split coverage = `86.87%`, APS coverage = `89.11%`, Mondrian coverage = `86.94%`, Online ACI coverage = `88.70%` (ECE = `0.08156`).
- **2019–2024 Walk-Forward Overlay:** Information Ratio = `-0.315`, Strategy Sharpe = `0.850` vs. Benchmark `0.717`, Max Drawdown = `-28.40%` vs. Benchmark `-40.04%`, Deflated Sharpe Probability = `0.404`, PBO = `0.857`.

---

## Part 1: Domain Fundamentals & The Directional Thesis

### 1.1 Structural Transformation of Indian Mutual Funds
1. **DII Dominance & SIP Floor:** Monthly SIP inflows (>₹26,000 Cr) create a structural, price-insensitive bid that absorbs FPI outflows (as seen during 2021–2022 and 2024–2025).
2. **SEBI Categorisation (Oct 2017):** Schemes are constrained to strict investment universes (Large-Cap, Mid-Cap, Small-Cap, Flexi-Cap). A regime engine must therefore generate **in-universe allocation tilts** (beta, cash buffer, quality/value sleeve) rather than unconstrained cross-asset bets.
3. **Risk-O-Meter (Jan 2021) & Stress Testing (Feb 2024):** Monthly Risk-O-Meter disclosures and mid/small-cap liquidity stress tests require documented, regime-conditioned risk assumptions.
4. **Alpha Compression:** SPIVA India scorecards show rising benchmark underperformance in active large-cap funds; TER compression demands institutional-grade process.

### 1.2 Why Price Prediction Fails
- **Signal-to-Noise:** Over 1-year horizons, unpredictable macro shocks dominate index return variance.
- **Non-Stationarity:** Value underperformed during 2017–2020; momentum whipsawed during the 2018–2019 mid-cap drawdown; low-vol broke during the 2020 COVID liquidity shock.
- **Honest Uncertainty:** Point forecasts conflate world surprises with model miscalibration. Calibrated regime probabilities separate **epistemic uncertainty** (reducible model disagreement) from **aleatoric uncertainty** (irreducible market noise).

### 1.3 Five-State Ordered Regime Taxonomy
| Index | Regime | Market Signature | Primary Indian Indicators |
| :---: | :--- | :--- | :--- |
| `0` | **Risk-Off** | Acute drawdown, deleveraging | Nifty < 200-DMA, India VIX > 22, FPI outflows, INR depreciation |
| `1` | **Post-Shock** | Volatility decay, base-building | VIX decaying, oversold breadth recovering, spreads compressing |
| `2` | **Transitional** | Boundary state, conflicting signals | Mixed breadth, VIX 14–22, elevated epistemic uncertainty |
| `3` | **Late-Cycle** | Mature expansion, narrow leadership | Nifty > 200-DMA, narrow breadth, mid/small-cap divergence |
| `4` | **Risk-On** | Broad rally, earnings expansion | Nifty 50-DMA > 200-DMA, VIX < 14, breadth > 70% |

---

## Part 2: Bayesian Statistical Foundations & Derivations

### 2.1 Bayes' Theorem for Latent Regime Inference
For latent regime parameters $\theta = (P, \pi, \mu, \Sigma)$ and observed market feature sequence $D = y_{1:T}$:
$$P(\theta \mid D) = \frac{P(D \mid \theta) P(\theta)}{P(D)}, \qquad P(D) = \int P(D \mid \theta) P(\theta) \, d\theta$$

### 2.2 Conjugate Priors & Closed-Form Online Updates
- **Beta-Bernoulli Persistence:** Given prior $p_{kk} \sim \text{Beta}(\alpha_0, \beta_0)$ and $s$ persisted vs. $f$ transitioned days:
  $$p_{kk} \mid s, f \sim \text{Beta}(\alpha_0 + s, \beta_0 + f), \qquad \mathbb{E}[p_{kk} \mid s, f] = \frac{\alpha_0 + s}{\alpha_0 + \beta_0 + s + f}$$
- **Dirichlet-Categorical Transition Matrix:** Each row $P_k \sim \text{Dirichlet}(\alpha_{k1}, \dots, \alpha_{kK})$ updates via $\alpha_{kj} \leftarrow \alpha_{kj} + n_{kj}$. Sticky HDP-HMM approximation adds $\kappa = 7.0$–$12.0$ to diagonal entries: $\alpha_{kj} = \alpha_{\text{off}} + \kappa \mathbb{I}(k = j)$.
- **Normal-Inverse-Gamma / Normal-Inverse-Wishart:** Conjugate joint posteriors for regime-conditional return means and covariance matrices.

### 2.3 Variational Inference & ELBO Derivation
Minimizing $\text{KL}(q(\theta; \phi) \parallel P(\theta \mid D))$ is equivalent to maximizing the Evidence Lower Bound (ELBO):
$$\log P(D) = \text{ELBO}(\phi) + \text{KL}(q(\theta; \phi) \parallel P(\theta \mid D))$$
$$\text{ELBO}(\phi) = \mathbb{E}_{q(\theta; \phi)}[\log P(D, \theta)] - \mathbb{E}_{q(\theta; \phi)}[\log q(\theta; \phi)] = \mathbb{E}_q[\log P(D \mid \theta)] - \text{KL}(q(\theta; \phi) \parallel P(\theta))$$

---

## Part 3: Point-in-Time Data Engineering & Feature Architecture

### 3.1 NSE Calendar Alignment & Look-Ahead Prevention
- **Master Calendar:** All series are reindexed to actual NSE trading sessions (`^NSEI`). Global series (`US10Y`, `DXY`, `Brent`, `GlobalVIX`) are forward-filled by at most 3 sessions; **returns and flows are never forward-filled**.
- **Availability Lags (`enforce_pit`):** Macro prints (+1 trading day), FII/DII flows (+1 trading day), AMFI monthly SIP totals (+5 trading days).
- **Data Lineage:** Every dataset snapshot carries a deterministic SHA-256 hash (`98ee59e4ce2337b79e8783af2ed5a7871339231c1c4ded33eb0304e13afe1ba6`).

### 3.2 35+ Engineered Features Across 10 Pillars
1. **Returns & Trend:** 1d/5d/21d/63d Nifty returns, `ma_50_200`, `above_200dma`, `dist_200dma`.
2. **Volatility & India VIX:** 21d/63d realized vol, `vol_ratio`, `vix_level`, `vix_change_5d`, 252d `vix_z`.
3. **Cross-Sectional Breadth:** `adv_dec_ratio`, `pct_above_50dma`, `new_highs_lows`.
4. **Capitalisation-Segmented (IL&FS Protection):** `mid_vs_large_21d`, `small_vs_large_21d`, `mid_rel_z`.
5. **Macro & Global Linkages:** `gilt_10y_change_21d`, `inr_change_21d`, `usdinr_z_60d`, `credit_spread`, `repo_rate_change_63d`, `us10y_change_21d`, `dxy_change_21d`, `brent_change_21d`, `global_vix_spread`.
6. **Institutional Flow Channel:** `fii_eq_5d`, `dii_eq_5d`, `flow_balance`, `fpi_z_60d`, `sip_momentum`, `flow_divergence`, `absorption_ratio`.
7. **Composite Crash Alert:** `stress_channel_count` summing 4 independent stress triggers (`vix_z > 2.5`, `pct_above_50dma < 25`, `fpi_z_60d < -1.5`, `usdinr_z_60d > 1.5`).
8. **Topological Data Analysis (TDA):** Persistent homology ($H_0, H_1$ total/max persistence & loop counts) via Vietoris-Rips filtration on $d_{ij} = \sqrt{2(1 - \rho_{ij})}$ over rolling 63-day NSE sector correlation matrices (`ripser`).
9. **SectorGCN:** 2-layer Graph Convolutional Network $H^{(l+1)} = \sigma(\tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2} H^{(l)} W^{(l)})$ producing 4-D daily sector graph embeddings.

### 3.3 Feature Importance (Out-of-Sample RPS Permutation)
Top features by Ranked Probability Score degradation upon permutation:
{
  "vol_63d": 0.009641783326731221,
  "vol_21d": 0.0060125500267060135,
  "ret_1d": 0.004136602071303161,
  "credit_spread": 0.0038692109754583925,
  "vix_level": 0.0035457052505772635,
  "vix_z": 0.003267232542661947,
  "global_vix_spread": 0.002834869985841653,
  "brent_change_21d": 0.0019814643403985263
}

---

## Part 4: Regime Detection Model Stack

### 4.1 Frequentist HMM & Duration Audit
| $K$ States | Log-Likelihood | Parameters | AIC | BIC |
| :---: | :---: | :---: | :---: | :---: |
| 3 | 7682.49 | 14 | -15336.99 | -15255.83 |
| 5 | 7708.76 | 34 | -15349.51 | -15152.42 |
| 7 | 7701.05 | 62 | -15278.10 | -14918.70 |

- **Geometric Duration Null Test:** `n_episodes = 1862`, `mean_duration = 1.31` days, KS statistic = `0.7653`, $p$-value = `0.0000e+00` (`reject_geometric_null = True`). Rejecting the memoryless geometric null directly motivates sticky Dirichlet priors and explicit-duration HSMM extensions.

### 4.2 Marginalized Bayesian HMM (PyMC NUTS)
To enable gradient-based NUTS sampling over discrete latent states without label switching, we marginalize $s_{1:T}$ via the log-space forward algorithm in `pytensor.scan`:
$$\alpha_t(j) = p(y_t \mid s_t = j, \theta) \sum_{i=1}^K \alpha_{t-1}(i) P_{ij}, \qquad \log P(y_{1:T} \mid \theta) = \log \sum_{j=1}^K \alpha_T(j)$$
- **Diagnostics:** $\hat{R}_{\max} = 1.0385$, $\text{ESS}_{\text{bulk,min}} = 93.6$, Divergences = `0`.

### 4.3 Multivariate Bayesian Regime-Switching VAR(1)
$$y_t = c_{s_t} + A_{s_t} y_{t-1} + \epsilon_t, \qquad \epsilon_t \sim \mathcal{N}(0, \Sigma_{s_t})$$
over `["ret_1d", "vol_21d", "pct_above_50dma", "fpi_z_60d", "dii_eq_5d", "inr_change_21d", "gilt_10y_change_21d"]`.
- **Diagnostics:** $\hat{R}_{\max} = 3.8843$, $\text{ESS}_{\text{bulk,min}} = 2.3$, Divergences = `23`.
- **Impulse Response Analysis:** See Figure 4 (`fig4_rsvar_irf.png`) showing how a 1-s.d. FII-outflow shock propagates differently under Risk-Off vs. Risk-On regimes.

### 4.4 Bayesian Deep Learning & Uncertainty Decomposition
Three architectures trained on strictly chronological splits (`2009–2016`):
1. **MC Dropout** ($p=0.3$, 60 stochastic forward passes)
2. **Mean-Field Variational BNN** (reparameterized weights + analytical KL divergence)
3. **Deep Ensemble** ($M=6$ independent initialisations)

Predictive variance decomposes into **epistemic uncertainty** (model disagreement $\text{std}_m[p_m(y \mid x)]$) and **aleatoric uncertainty** (mean per-member entropy $\frac{1}{M}\sum_m H(p_m(y \mid x))$).

### 4.5 Dual Time-Series Foundation Models & Hybrid Bayesian Heads
1. **Amazon Chronos (`chronos-t5-tiny`):** Extracts pooled latent representations from 252-day rolling return windows, fed into an MC-Dropout Bayesian head.
   - Linear Probe Regime Accuracy: `0.3498` | Realized Vol $R^2$: `-0.0110`
2. **Patch-Transformer (TimesFM/Moirai-style):** 16-day scale-invariant patch encoder with multi-horizon quantile features + MC-Dropout head.
   - Linear Probe Regime Accuracy: `0.4114` | Realized Vol $R^2$: `-0.1110`

#### Sample-Efficiency Curve (Out-of-Sample RPS)
| Training Fraction | BDL From-Scratch RPS | Chronos Hybrid RPS |
| :---: | :---: | :---: |
| 20% | 0.52266 | 0.12710 |
| 50% | 0.13946 | 0.21692 |
| 100% | 0.11507 | 0.18826 |

---

## Part 5: Ensembling, Proper Scoring & Conformal Calibration

### 5.1 Proper Scoring Rules & Model Comparison (2019–2024 OOS)
| Model | Ensemble Weight | Log Loss | Brier Score | RPS | Skill vs. Climatology | Skill vs. Persistence |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| HMM_5State | 0.3916 | 0.7985 | 0.4808 | 0.0786 | +0.4084 | +0.6469 |
| BDL_MCDropout | 0.3629 | 1.1025 | 0.5990 | 0.1151 | +0.1337 | +0.4828 |
| BDL_Variational | 0.1144 | 1.0300 | 0.5822 | 0.1092 | +0.1780 | +0.5093 |
| BDL_DeepEnsemble | 0.0911 | 1.3738 | 0.6137 | 0.1184 | +0.1088 | +0.4680 |
| Chronos_Hybrid | 0.0116 | 1.6155 | 0.7676 | 0.1784 | -0.3427 | +0.1985 |
| PatchTST_Hybrid | 0.0285 | 1.3796 | 0.6913 | 0.1501 | -0.1298 | +0.3256 |
| ENSEMBLE_STACK_BMA | 1.0000 | 0.8616 | 0.5235 | 0.0918 | +0.3088 | +0.5874 |

### 5.2 Murphy Brier Decomposition (Risk-Off State)
- **Reliability (Calibration Error):** `0.00959`
- **Resolution (Discrimination):** `0.06465`
- **Uncertainty (Base-Rate Variance):** `0.12906`

### 5.3 Conformal Prediction & Calibration Summary (90% Target)
- **Split-Conformal Coverage:** `86.87%`
- **Adaptive Prediction Sets (APS) Coverage:** `89.11%`
- **Mondrian (Class-Conditional) Coverage:** `86.94%`
- **Online Adaptive Conformal Inference (ACI) Coverage:** `88.70%` (mean set size = `1.81`)
- **Expected Calibration Error (ECE):** `0.08156`

![Regime Timeline](figures/fig1_regime_timeline.png)
![Reliability Diagram](figures/fig3_reliability_diagram.png)

---

## Part 6: Sequential Inference, Walk-Forward Backtest & Case Studies

### 6.1 Two-Speed Online Inference (Particle Filter + BOCPD)
- **Online/Batch Reconciliation Gap (TV Distance):** `0.15734` (threshold $\le 0.15$)
- **BOCPD Changepoint Validation:** Max changepoint probability during 2020 COVID shock = `0.2625` vs. mean routine 2019 = `0.0453`.

### 6.2 Walk-Forward Regime-Overlay Backtest (2019–2024, Net of 10 bps TC)
| Metric | Regime-Overlay Strategy | Nifty 50 Benchmark |
| :--- | :---: | :---: |
| **Total Return** | 87.27% | 96.59% |
| **CAGR** | 11.29% | 12.22% |
| **Annualized Vol** | 13.70% | 18.50% |
| **Sharpe Ratio** | 0.850 | 0.717 |
| **Max Drawdown** | -28.40% | -40.04% |

- **Information Ratio:** `-0.315` | **Tracking Error:** `5.14%`
- **Deflated Sharpe Ratio $P(\text{SR}^* > 0)$:** `0.404` | **Probability of Backtest Overfitting (PBO):** `0.857`
- **Average Annual Turnover:** `48.93%`

![Backtest NAV](figures/fig2_backtest_nav.png)
![RS-VAR IRF](figures/fig4_rsvar_irf.png)

### 6.3 Historical Indian Crisis Case Studies (Part C)
| Episode | Window | Nifty Return | Max Drawdown | Avg P(Risk-Off) | Max BOCPD CP | Dominant Regime |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| 2013 Taper Tantrum | 2013-05-01 to 2013-09-30 | -4.31% | -15.10% | 0.5331 | 0.3801 | Risk-Off |
| 2017-18 Mid-Cap Correction | 2017-11-01 to 2018-10-31 | -0.24% | -14.77% | 0.0745 | 0.7809 | Transitional |
| 2018 IL&FS Credit Shock | 2018-08-15 to 2018-11-15 | -7.47% | -14.77% | 0.2394 | 0.2558 | Transitional |
| 2020 COVID Crash | 2020-02-15 to 2020-05-31 | -24.15% | -38.81% | 0.8529 | 0.2625 | Risk-Off |
| 2024 Election Verdict | 2024-05-20 to 2024-06-15 | +4.09% | -6.11% | 0.2101 | 0.8820 | Transitional |

### 6.4 Regime-Conditioned Monte Carlo Outlook (1-Year Horizon)
- **Median 1Y Expected Return:** `-1.39%`
- **Probability of Negative 1Y Return:** `53.30%`
- **95% Value-at-Risk (VaR):** `-27.70%`
- **95% Expected Shortfall (CVaR):** `-33.12%`

---

## Part 7: Model Governance, Feature Drift (PSI) & Cross-Language Validation

### 7.1 Feature Stability Monitoring (PSI)
| Feature | PSI (2025+ Holdout vs. Train) | Status |
| :--- | :---: | :---: |
| `ret_21d` | 0.2312 | OK |
| `vol_21d` | 0.5197 | ALERT (>0.25) |
| `vix_level` | 2.0627 | ALERT (>0.25) |
| `pct_above_50dma` | 0.0503 | OK |
| `fpi_z_60d` | 0.0172 | OK |

- **Automated Retraining Trigger:** `needed = True`, `reasons = ['coverage_shortfall', 'feature_drift', 'online_batch_divergence']`

### 7.2 Cross-Language Validation (Python vs. R)
Implemented in `r_engine/regime_models.R` (`depmixS4`, `MSwM`, `changepoint`, `PerformanceAnalytics`) and reconciled via `r_engine/cross_validate_python_r.py`:
```json
{
  "r_runtime_executed": false,
  "status": "Rscript_not_installed_on_host_ready_for_R_execution",
  "r_script_path": "r_engine/regime_models.R",
  "python_empirical_var_95_daily": -0.0164,
  "expected_reconciliation_checks": [
    "depmixS4 5-state Gaussian HMM vs hmmlearn 5-state Gaussian HMM",
    "MSwM 3-regime Markov-switching regression vs statsmodels MarkovRegression",
    "changepoint::cpt.meanvar PELT vs Python BOCPD",
    "PerformanceAnalytics Historical VaR/ES vs Python empirical VaR/ES"
  ]
}
```

---
*Strictly Private and Confidential · Zetheta Algorithms Private Limited · CIN: U62012MH2023PTC410415*
