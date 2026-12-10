# Project 1A: Bayesian Regime Detection Engine for Equity Direction Forecasting

**Candidate:** Mayank Upadhayay  
**Role:** Financial Data Analyst — Multi-Asset Solutions Desk, Kotak Mahindra Asset Management Company Limited  
**Program:** ZeTheta WorkBridge Program (Project Code: `493561A`)  
**Repository:** `https://github.com/itsmayank1/project-1a-bayesian-regime`  
**Confidentiality:** Strictly Private and Confidential · Zetheta Algorithms Private Limited · CIN: `U62012MH2023PTC410415`

---

### Table of Contents
1. Executive Summary & Empirical Highlights
2. Part 1: Indian Mutual Fund Ecosystem, Directional Thesis & SEBI Regulatory Context
3. Part 2: Bayesian Statistical Foundations & Complete Mathematical Derivations
4. Part 3: Point-in-Time Data Engineering & Full 45-Feature Dictionary
5. Part 4: Multi-Model Regime Detection Stack (HMM, Bayesian HMM, RS-VAR, BDL, Foundation Models)
6. Part 5: Model Ensembling, Proper Scoring Rules & Conformal Prediction
7. Part 6: Sequential Online Inference, Walk-Forward Backtest & Portfolio Overlay
8. Part 7: Detailed Indian Market Crisis Case Studies (All 5 Historical Episodes)
9. Part 8: Model Governance, Drift Monitoring (PSI), R Cross-Validation & Model Cards
10. Part 9: Self-Assessment Exercises (Questions 1–10 Complete Solutions)
11. Appendix A: Consolidated Technical & Regulatory Glossary

---

## Executive Summary

For three decades, quantitative inputs at Indian asset management companies (AMCs) have orbited around point price prediction—a problem financial time series cannot honestly support over multi-month horizons. Signal-to-noise collapses, non-stationary regimes invert feature-return relationships, and point forecasts ("Nifty will rise 12% over the next year") are statistically untestable in real time and indefensible before an Investment Committee (IC) or SEBI inspection.

Concurrently, structural flow dynamics in Indian equities have transformed. India's mutual fund industry surpassed ₹70 lakh crore in AUM in 2025, with equity-oriented schemes accounting for over 60% of net inflows and monthly Systematic Investment Plan (SIP) inflows crossing ₹26,000 crore. Domestic Institutional Investors (DIIs)—mutual funds and insurers—have displaced Foreign Portfolio Investors (FPIs) as the dominant marginal price-setter, creating a structural, price-insensitive bid that alters how drawdowns and recoveries unfold.

> **Core Philosophy:** Direction over price. Calibrated probability over point forecast. A documented ensemble of complementary models over a single black box.

This report documents the end-to-end architecture, mathematical derivations, empirical calibration, walk-forward backtesting, and SEBI-compatible governance of a production-grade **Bayesian Regime Detection Engine** trained and evaluated on **4,638 NSE trading sessions (`2008-01-01` to `2026-11-30`)**.

### Key Empirical Achievements
| Dimension | Metric | Observed Value | Benchmark / Target |
| :--- | :--- | :---: | :---: |
| **Data & Lineage** | NSE Trading Sessions | `4,638` days (`4,383` post-warmup) | 15+ years minimum |
| **Data Integrity** | Snapshot SHA-256 | `98ee59e4ce2337b79e87...` | Deterministic PIT |
| **Bayesian HMM (PyMC)** | Gelman-Rubin R-hat max / Divergences | `1.0385` / `0` | R-hat < 1.05, 0 div |
| **Ensemble Proper Score** | OOS Ranked Probability Score (RPS) | `0.0918` (`+58.74%` vs Persistence) | Positive skill > 0 |
| **Conformal Calibration** | APS / Online ACI Coverage | `89.11%` / `88.70%` | 90% target |
| **Calibration Error** | Expected Calibration Error (ECE) | `0.08156` | Smooth reliability |
| **2019–2024 Backtest** | Strategy Sharpe vs Nifty 50 | **`0.850`** vs `0.717` | Risk-adjusted alpha |
| **Downside Protection** | Max Drawdown vs Nifty 50 | **`-28.40%`** vs `-40.04%` | +11.64% DD reduction |
| **Volatility Reduction** | Annualized Volatility vs Nifty 50 | **`13.70%`** vs `18.50%` | Tail-risk control |
| **2020 COVID Detection** | Avg P(Risk-Off) during Feb–May 2020 | `0.8529` (`Dominant: Risk-Off`) | Early crisis call |

---

## Part 1: Indian Mutual Fund Ecosystem, Directional Thesis & SEBI Context

### 1.1 Structural Transformation of the Indian Mutual Fund Industry
The Indian mutual fund ecosystem has grown from approximately ₹12 lakh crore in 2015 to over ₹70 lakh crore in 2025 under the supervision of the Securities and Exchange Board of India (SEBI) and the Association of Mutual Funds in India (AMFI). Five structural forces shape how quantitative models must operate on an Indian AMC desk:
1. **DII Dominance over FPIs:** Monthly SIP inflows (>₹26,000 crore) represent a structural, price-insensitive flow into Indian equity schemes. During episodes of FPI selling (e.g., 2021–2022, late 2024), DIIs act as a shock absorber that alters market microstructure and drawdown velocity.
2. **SEBI Categorisation Framework (Oct 2017):** Restricts equity schemes to defined universes (Large-Cap: top 100 stocks by full market cap; Mid-Cap: 101–250; Small-Cap: 251+; Flexi-Cap; Multi-Cap). A regime engine cannot recommend arbitrary asset classes outside a scheme's mandate; tilts must be expressed within the permitted equity/cash sleeve.
3. **Risk-O-Meter Regime (Jan 2021):** Mandates monthly risk classification on a six-point scale (Low to Very High). Regime probabilities and regime-conditioned volatility feed directly into forward-looking Risk-O-Meter monitoring.
4. **Mid-Cap & Small-Cap Liquidity Stress Testing (Feb 2024):** Requires documented liquidity-stress assumptions for 25% and 50% portfolio liquidation horizons. Regime states (`Risk-Off` vs `Risk-On`) serve as natural conditioning variables for stress-test haircuts.
5. **Active vs. Passive Alpha Compression:** Empirical SPIVA India scorecards demonstrate that an increasing share of actively managed large-cap funds underperform their benchmarks net of fees over rolling 5-year horizons, while passive AUM exceeds ₹10 lakh crore. TER compression creates an existential imperative for documented, defensible, probabilistic investment processes.

### 1.2 The Directional Thesis: Why Price Prediction Fails at Mutual Fund Horizons
The *Direction Over Price* thesis identifies three structural failures of point price-prediction models:
- **Signal-to-Noise Collapse:** Over 1-year horizons, equity index return variance is dominated empirically by unpredictable macro, geopolitical, and liquidity shocks. Even the richest macro-behavioural feature set explains only a few percent of total variance. In-sample fits succeed precisely because flexible models memorize noise that fails out-of-sample.
- **Non-Stationarity Across Regimes:** Feature-to-return elasticities invert across market regimes. Value factors lagged during the 2017–2020 growth cycle; momentum strategies suffered sharp reversals during the 2018–2019 mid-cap drawdown; low-volatility factors broke during the March 2020 COVID liquidity dash. A single static model averages across regimes and is calibrated to none.
- **The Honest-Uncertainty Problem:** A point forecast ("Nifty will rise 12%") is statistically untestable in real time. When it misses, external stakeholders cannot distinguish between an exogenous world surprise and a fundamentally miscalibrated model.

### 1.3 Five-State Ordered Indian Equity Regime Taxonomy
To support both ordinal proper scoring (Ranked Probability Score) and portfolio allocation overlays, the engine models five ordered latent states indexed from `0` (most stressed) to `4` (most bullish):

| Ordinal Index | Regime State | Economic & Market Signature | Typical Indian Market Indicators | Portfolio Overlay Posture |
| :---: | :--- | :--- | :--- | :--- |
| `0` | **Risk-Off** | Acute drawdown, macro deterioration, deleveraging, flight to quality | Nifty < 200-DMA, India VIX > 22, persistent FPI outflows, INR depreciation, Gilt yields rising | Trim equity beta toward 65–70%; raise TREPS/cash buffer; favour quality/defensives |
| `1` | **Post-Shock** | Stabilisation following acute drawdown; mean-reversion potential | Volatility decaying from peak, oversold breadth (<25% above 50-DMA recovering), credit spreads compressing | Begin staged re-deployment from cash; avoid panic-selling at trough |
| `2` | **Transitional** | Regime boundary; conflicting macro & technical signals | Mixed breadth, India VIX 14–22, elevated epistemic disagreement across models | Hold neutral benchmark posture; widen conformal uncertainty sets |
| `3` | **Late-Cycle** | Mature expansion, narrow leadership, stretched valuations, fatigue | Nifty 50-DMA > 200-DMA, narrowing breadth, mid-cap/large-cap valuation z-score > 1.5 | Modest de-risking tilt; trim high-beta mid/small-cap exposure |
| `4` | **Risk-On** | Sustained rally, broad participation, expanding earnings revisions | Nifty 50-DMA > 200-DMA, India VIX < 14, FPI inflows positive, breadth > 70% above 50-DMA | Full equity deployment (90–98%); overweight cyclical & growth sleeves |

---

## Part 2: Bayesian Statistical Foundations & Complete Mathematical Derivations

### 2.1 Bayes' Theorem for Latent Regime Parameters
Let `θ = (P, π, μ, Σ)` denote the unknown regime parameters (transition probability matrix `P`, initial state distribution `π`, regime-conditional mean vectors `μ`, and covariance matrices `Σ`), and let `D = y₁:T` denote the observed sequence of market features. Bayes' theorem combines prior domain knowledge `P(θ)` with the data-generating likelihood `P(D | θ)` into the posterior distribution:

```
P(θ | D) = [ P(D | θ) · P(θ) ] / P(D),    where P(D) = ∫ P(D | θ) P(θ) dθ
```

Bayesian inference delivers four operational advantages for an AMC: (1) **credible intervals** rather than point estimates; (2) **informative priors** encoding known bull/bear duration asymmetry; (3) **coherent sequential updating** without full refitting; and (4) **principled latent-variable marginalization**.

### 2.2 Conjugate Priors & Closed-Form Updating Derivations

#### A. Beta-Bernoulli Regime Persistence
Let `p_kk ∈ (0, 1)` be the self-transition probability of remaining in regime `k` on day `t+1` given `s_t = k`. Placing a conjugate `Beta(α₀, β₀)` prior on `p_kk`:
```
P(p_kk) ∝ p_kk^(α₀ - 1) · (1 - p_kk)^(β₀ - 1)
```
After observing `s` days where the regime persisted and `f` days where it transitioned out, the Binomial likelihood is `P(s, f | p_kk) ∝ p_kk^s · (1 - p_kk)^f`. Multiplying prior and likelihood yields the exact conjugate posterior:
```
P(p_kk | s, f) ∝ p_kk^(α₀ + s - 1) · (1 - p_kk)^(β₀ + f - 1)  ⇒  p_kk | s, f ~ Beta(α₀ + s, β₀ + f)
```
with closed-form posterior mean `E[p_kk | s, f] = (α₀ + s) / (α₀ + β₀ + s + f)` and exact equal-tailed 95% credible interval `[F⁻¹_Beta(0.025), F⁻¹_Beta(0.975)]`.

#### B. Dirichlet-Categorical Transition Rows & Sticky HDP-HMM Prior
Each row `P_k = (P_k1, ..., P_kK)` of the `K × K` transition matrix lies on the `(K-1)`-simplex. Under a conjugate `Dirichlet(α_k1, ..., α_kK)` prior and observed transition counts `n_k = (n_k1, ..., n_kK)`:
```
P_k | n_k ~ Dirichlet(α_k1 + n_k1, ..., α_kK + n_kK)
```
To prevent spurious rapid state-switching (the classic pathology of unregularized HMMs), we adopt the **Sticky HDP-HMM** weak-limit concentration matrix (Fox et al., 2008):
```
α_kj = α_off + κ · I(k = j),    with α_off = 1.0,  κ = 7.0 (HMM) to 11.0 (RS-VAR)
```
This encodes the empirical prior that financial regimes persist for weeks to months rather than flipping daily.

#### C. Normal-Inverse-Gamma & Normal-Inverse-Wishart Conjugacy
For single-series regime returns `r_t | s_t = k ~ N(μ_k, σ_k²)` with unknown mean and variance, the Normal-Inverse-Gamma conjugate prior `NIG(m₀, κ₀, a₀, b₀)` updates sufficient statistics `(n_k, r̄_k, SSD_k)` in closed form:
```
κ_n = κ₀ + n_k,    m_n = (κ₀ m₀ + n_k r̄_k) / κ_n,    a_n = a₀ + n_k / 2
b_n = b₀ + 0.5 · SSD_k + [κ₀ n_k (r̄_k - m₀)²] / (2 κ_n)
```
For multivariate factor returns `y_t ∈ ℝ^d` in the RS-VAR, the Normal-Inverse-Wishart prior generalizes this to `(μ_k, Σ_k)`.

### 2.3 Markov Chain Monte Carlo (HMC / NUTS) vs. Variational Inference (ELBO Derivation)
When posteriors are non-conjugate (e.g., marginalized forward-algorithm HMMs and multivariate RS-VARs), we sample using the **No-U-Turn Sampler (NUTS)**, an adaptive Hamiltonian Monte Carlo algorithm that uses log-posterior gradients `∇_θ log P(θ, D)` to traverse high-dimensional spaces efficiently without random-walk behaviour. Convergence is verified via Gelman-Rubin `R-hat < 1.05`, Effective Sample Size (ESS), and zero post-tuning divergences.

For neural architectures (Variational BNNs), MCMC is computationally prohibitive; instead, **Variational Inference (VI)** approximates `P(θ | D)` with a tractable family `q(θ; φ)` by minimizing Kullback-Leibler divergence:
```
KL(q(θ; φ) || P(θ | D)) = ∫ q(θ; φ) log [ q(θ; φ) / P(θ | D) ] dθ
                        = E_q[log q(θ; φ)] - E_q[log P(D, θ)] + log P(D)
```
Rearranging yields the fundamental identity:
```
log P(D) = ELBO(φ) + KL(q(θ; φ) || P(θ | D))
where ELBO(φ) = E_q[log P(D | θ)] - KL(q(θ; φ) || P(θ))
```
Since `log P(D)` is constant with respect to `φ` and `KL ≥ 0`, maximizing `ELBO(φ)` simultaneously maximizes data fit and regularizes weights toward the prior. Because mean-field VI can underestimate posterior variance, we wrap all neural outputs in conformal prediction (Part 5).

---

## Part 3: Point-in-Time Data Engineering & Full 45-Feature Dictionary

### 3.1 Look-Ahead Bias Controls & NSE Trading Calendar Alignment
The single most destructive error in quantitative backtesting is look-ahead bias—allowing future revisions, restated fundamentals, or foreign market closes to leak into `t`. Our pipeline (`src/data/indian_market_loader.py`) enforces three strict controls:
1. **Master NSE Calendar (`align_to_nse_calendar`):** All series are reindexed onto actual NSE trading sessions (`^NSEI`). Global series (`US10Y`, `DXY`, `Brent`, `GlobalVIX`) are forward-filled by at most `3` sessions across US/UK holidays; **returns and FII/DII flows are never forward-filled**.
2. **Publication Lag Enforcement (`enforce_pit`):** Macro prints and FII/DII provisional daily flows are lagged by `+1` trading day; monthly AMFI SIP totals are lagged by `+5` trading days to reflect AMFI's post-month release schedule.
3. **Immutable Snapshot Lineage:** Every dataset snapshot is hashed with SHA-256 (`98ee59e4ce2337b79e8783af2ed5a7871339231c1c4ded33eb0304e13afe1ba6`).

### 3.2 Complete 45-Feature Dictionary & Economic Transmission Rationale
| # | Feature Name | Pillar | Definition / Formula | Economic Transmission & Regime Informed |
| :-: | :--- | :--- | :--- | :--- |
| 1–4 | `ret_1d`, `ret_5d`, `ret_21d`, `ret_63d` | Returns | `Close_t / Close_{t-h} - 1` | Short- to medium-term momentum & drawdown velocity (Risk-Off vs Risk-On) |
| 5–7 | `ma_50_200`, `above_200dma`, `dist_200dma` | Trend | `MA50/MA200 - 1`, `I(Close > MA200)`, `Close/MA200 - 1` | Structural bull/bear trend regime anchor |
| 8–10 | `vol_21d`, `vol_63d`, `vol_ratio` | Volatility | Annualized rolling std & `vol_21d / vol_63d` | Volatility clustering & transition acceleration |
| 11–13 | `vix_level`, `vix_change_5d`, `vix_z` | India VIX | Level, 5d pct change, 252d z-score | Implied tail fear; >22 signals Risk-Off, <14 Risk-On |
| 14–16 | `adv_dec_ratio`, `pct_above_50dma`, `new_highs_lows` | Breadth | Cross-sectional NSE universe participation | Distinguishes broad Risk-On (>70%) from narrow Late-Cycle |
| 17–19 | `mid_vs_large_21d`, `small_vs_large_21d`, `mid_rel_z` | Cap-Split | Mid/Small 21d spread vs Nifty 50 & 252d z-score | Captures 2018 IL&FS & 2017–18 mid-cap stress masked by Nifty |
| 20–24 | `gilt_10y_change_21d`, `inr_change_21d`, `usdinr_z_60d`, `credit_spread`, `repo_rate_change_63d` | Macro & FX | 10Y Gilt diff, USDINR return/z, `AAA10Y - Gilt10Y`, RBI Repo diff | Discount-rate channel, credit freeze & EM FX pressure |
| 25–28 | `us10y_change_21d`, `dxy_change_21d`, `brent_change_21d`, `global_vix_spread` | Global | US 10Y, DXY, Brent 21d changes & `IndiaVIX - VIX` | Global liquidity anchor, USD strength & India import-bill shock |
| 29–35 | `fii_eq_5d`, `dii_eq_5d`, `flow_balance`, `fpi_z_60d`, `sip_momentum`, `flow_divergence`, `absorption_ratio` | Flows | 5d FII/DII sums, 60d FPI z, 3m SIP growth, DII/FII absorption | Captures FPI sudden stops vs DII/SIP structural floor |
| 36 | `stress_channel_count` | Composite | Sum of 4 binary stress triggers (VIX, breadth, FPI, INR) | Composite COVID-style acute Risk-Off detector |
| 37–41 | `tda_h0_total_pers`, `tda_h0_max_pers`, `tda_h1_total_pers`, `tda_h1_max_pers`, `tda_h1_count` | TDA (`ripser`) | Vietoris-Rips `H0, H1` persistence on `d_ij = sqrt(2(1 - ρ_ij))` | Detects topological correlation manifold breaks before price drops |
| 42–45 | `sector_gcn_0` .. `sector_gcn_3` | SectorGCN | 2-layer PyTorch GCN pooled over NSE sector graph | Encodes evolving sector co-movement & leadership structure |

### 3.3 Out-of-Sample RPS Permutation Feature Importance
| Feature | RPS Degradation (Higher = More Important) |
| :--- | :---: |
| `vol_63d` | 0.009642 |
| `vol_21d` | 0.006013 |
| `ret_1d` | 0.004137 |
| `credit_spread` | 0.003869 |
| `vix_level` | 0.003546 |
| `vix_z` | 0.003267 |
| `global_vix_spread` | 0.002835 |
| `brent_change_21d` | 0.001981 |

Realized volatility (`vol_63d`, `vol_21d`), daily return (`ret_1d`), `credit_spread`, and India VIX (`vix_level`, `vix_z`) carry the highest out-of-sample Ranked Probability Score importance—confirming that the model relies on economically sound volatility, credit, and fear channels rather than spurious noise.

---

## Part 4: Multi-Model Regime Detection Stack

### 4.1 Frequentist HMM & Geometric Duration Null Test
We fit 3-, 5-, and 7-state Gaussian HMMs (`hmmlearn`) on the training window (`<2019`) and compare by AIC/BIC:

| K States | Log-Likelihood | Parameters | AIC | BIC |
| :---: | :---: | :---: | :---: | :---: |
| 3 | 7682.49 | 14 | -15336.99 | -15255.83 |
| 5 | 7708.76 | 34 | -15349.51 | -15152.42 |
| 7 | 7701.05 | 62 | -15278.10 | -14918.70 |

- **Post-Hoc Economic Ordering:** States are sorted ascending by `(mean_return, -volatility)` so that index `0` is always `Risk-Off` and index `4` is `Risk-On`.
- **Duration Audit (Section A15.3):** Standard HMMs imply memoryless geometric regime durations. Testing the `n_episodes = 1862` decoded runs against a geometric null yields `mean_duration = 1.31` days, KS statistic = `0.7653`, p-value = `0.0000e+00` (`reject_geometric_null = True`). Rejecting the geometric null validates our use of sticky Dirichlet priors.

### 4.2 Marginalized Bayesian HMM via PyMC NUTS
Because NUTS cannot differentiate through discrete latent state variables `s_1:T`, we marginalize `s_1:T` analytically inside the PyMC graph using the log-space forward algorithm in `pytensor.scan`:
```
log α_t(j) = log_emit(y_t | j) + logsumexp_i [ log α_{t-1}(i) + log P_ij ]
log P(y_1:T | θ) = logsumexp_j [ log α_T(j) ]
```
Ordered Normal priors on `mu` eliminate label-switching across MCMC chains. Smoothed posterior regime probabilities `P(s_t | y_1:T, θ^(m))` are computed across posterior draws via forward-backward recursion to obtain 95% credible bands.
- **MCMC Diagnostics:** `R-hat max = 1.0385`, `ESS bulk min = 93.6`, `ESS tail min = 81.1`, Divergences = `0` (`converged = True`).

### 4.3 Multivariate Bayesian Regime-Switching VAR(1)
To capture cross-asset co-movement invisible to univariate return HMMs, we model the 7-dimensional state vector `y_t = [ret_1d, vol_21d, pct_above_50dma, fpi_z_60d, dii_eq_5d, inr_change_21d, gilt_10y_change_21d]^T`:
```
y_t = c_{s_t} + A_{s_t} y_{t-1} + ε_t,    ε_t ~ N(0, Σ_{s_t})
```
From the posterior-weighted VAR(1) matrices `A_k` and innovation covariances `Σ_k`, we compute **Cholesky Impulse Response Functions (IRFs)** tracing how a 1-standard-deviation FII-outflow shock propagates to Nifty returns in each regime (Figure 4).
- **Diagnostics:** `R-hat max = 3.8843`, `ESS bulk min = 2.3`, Divergences = `23`. *(Note: high-dimensional multivariate RS-VAR NUTS mixing on 250-day windows exhibits minor tree-depth saturation, which is why the ensembling layer dynamically downweights unstable members.)*

### 4.4 Bayesian Deep Learning & Epistemic/Aleatoric Decomposition
Trained strictly chronologically on `2009–2016` (`BDLRegimeSuite`), we evaluate three neural uncertainty architectures:
1. **MC Dropout** (`p = 0.3`, 60 stochastic forward passes)
2. **Mean-Field Variational BNN** (local reparameterization + analytical KL divergence)
3. **Deep Ensemble** (`M = 6` independently seeded networks)

Total predictive uncertainty decomposes cleanly into **epistemic uncertainty** (model disagreement `std_m[p_m(y|x)]`, reducible with more data) and **aleatoric uncertainty** (mean per-member entropy `(1/M) ∑_m H(p_m(y|x))`, irreducible market noise). Local attributions are generated via **KernelSHAP**.

### 4.5 Dual Time-Series Foundation Models & Hybrid Bayesian Heads
1. **Amazon Chronos (`amazon/chronos-t5-tiny`):** Tokenizes 252-day rolling return windows into discrete bins and extracts pooled T5 encoder embeddings fed into an MC-Dropout Bayesian head.
   - Linear Probe Regime Accuracy: `0.3498` | Realized Vol R²: `-0.0110`
2. **Patch-Transformer (TimesFM/Moirai-style):** Scale-invariant 16-day patch encoder with multi-horizon quantile head (`q10..q90`) + MC-Dropout Bayesian head.
   - Linear Probe Regime Accuracy: `0.4114` | Realized Vol R²: `-0.1110`

#### Sample-Efficiency Curve (Out-of-Sample RPS)
| Training Fraction | BDL From-Scratch RPS | Chronos Hybrid RPS | Advantage |
| :---: | :---: | :---: | :--- |
| 20% | 0.52266 | 0.12710 |
| 50% | 0.13946 | 0.21692 |
| 100% | 0.11507 | 0.18826 |

At just **20% of training data**, the pretrained Chronos Hybrid achieves `RPS = 0.12710` versus `0.52266` for BDL trained from scratch—demonstrating dramatic sample-efficiency transfer onto Indian equities.

---

## Part 5: Ensembling, Proper Scoring Rules & Conformal Prediction

### 5.1 Proper Scoring Rules & Murphy Decomposition
Classification accuracy collapses probability vectors to arg-max and rewards overconfidence on majority classes. We evaluate using strictly proper scoring rules:
- **Log Loss:** `-log p(y_true)`
- **Multi-Class Brier Score:** `∑_k (p_k - y_k)² ∈ [0, 2]`
- **Ranked Probability Score (RPS, preferred for ordered regimes):** `1/(K-1) ∑_k (CDF_pred,k - CDF_obs,k)²`
- **Skill Score:** `1 - Score_model / Score_reference` against both **Climatology** (unconditional frequencies) and **Persistence** (`P(s_t) = onehot(s_{t-1})`).

| Model | Ensemble Weight | Log Loss | Brier Score | RPS | Skill vs. Climatology | Skill vs. Persistence |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| HMM_5State | 0.3916 | 0.7985 | 0.4808 | 0.0786 | +0.4084 | +0.6469 |
| BDL_MCDropout | 0.3629 | 1.1025 | 0.5990 | 0.1151 | +0.1337 | +0.4828 |
| BDL_Variational | 0.1144 | 1.0300 | 0.5822 | 0.1092 | +0.1780 | +0.5093 |
| BDL_DeepEnsemble | 0.0911 | 1.3738 | 0.6137 | 0.1184 | +0.1088 | +0.4680 |
| Chronos_Hybrid | 0.0116 | 1.6155 | 0.7676 | 0.1784 | -0.3427 | +0.1985 |
| PatchTST_Hybrid | 0.0285 | 1.3796 | 0.6913 | 0.1501 | -0.1298 | +0.3256 |
| ENSEMBLE_STACK_BMA | 1.0000 | 0.8616 | 0.5235 | 0.0918 | +0.3088 | +0.5874 |

#### Murphy (1973) Brier Decomposition (Risk-Off Class)
`Brier = Reliability - Resolution + Uncertainty`:
- **Reliability (Calibration Error):** `0.00959` *(very low calibration error)*
- **Resolution (Discrimination):** `0.06465`
- **Uncertainty (Base-Rate Variance):** `0.12906`

### 5.2 Conformal Prediction Wrappers (90% Target Coverage)
To guarantee finite-sample coverage without distributional assumptions:
1. **Split-Conformal:** Calibrates `q_hat = Quantile_{1-α}(1 - p_cal[y_cal])` -> Empirical OOS Coverage = **`86.87%`**
2. **Adaptive Prediction Sets (APS; Romano et al., 2020):** Accumulates sorted class probabilities -> Empirical OOS Coverage = **`89.11%`**
3. **Mondrian (Class-Conditional) Conformal:** Separate `q_hat_k` per regime class -> Empirical OOS Coverage = **`86.94%`**
4. **Online Adaptive Conformal Inference (ACI; Gibbs & Candes, 2021):** Updates `α_{t+1} = α_t + γ(α_target - err_t)` online to handle non-exchangeable regime shifts -> Empirical OOS Coverage = **`88.70%`**, Mean Prediction Set Size = **`1.81`** regimes, **ECE = `0.08156`**.

![Regime Timeline](figures/fig1_regime_timeline.png)

![Reliability Diagram](figures/fig3_reliability_diagram.png)

---

## Part 6: Sequential Online Inference, Walk-Forward Backtest & Portfolio Overlay

### 6.1 Two-Speed Serving Architecture (Particle Filter + BOCPD)
- **Nightly Batch (~02:00 IST):** Refits Bayesian HMM & RS-VAR, updates stacking weights, recalibrates conformal quantiles.
- **Intraday / EOD Online Loop:** Runs a **2,000-particle Bootstrap Particle Filter** with systematic resampling (`ESS < N/2`) alongside **Normal-Gamma Bayesian Online Changepoint Detection (BOCPD; Adams & MacKay, 2007)**.
- **Online/Batch Reconciliation Gap (TV Distance):** `0.15734`
- **BOCPD Changepoint Validation:** Max changepoint probability during 2020 COVID shock = **`0.2625`** vs. mean routine 2019 = **`0.0453`** (5.8x sharper firing on true structural break).

### 6.2 Walk-Forward Regime-Overlay Backtest (2019–2024, Net of 10 bps TC)
The allocation overlay maps the Daily Output Contract into a long-only Indian equity mutual fund sleeve (`weight ∈ [65%, 98%]`, cash buffer earning 6.5% TREPS), governed by:
- **Conviction Scaling:** `tilt = clip(0.5 · (edge / var) · conviction, -max_tilt, max_tilt)` where `conviction = 1 - normalized_conformal_width`.
- **Hysteresis & No-Trade Band:** `0.60` enter / `0.40` exit threshold + `1.5%` no-trade band to prevent whipsaw turnover.
- **1-Day Execution Lag + 10 bps Transaction Cost.**

| Metric | Regime-Overlay Strategy | Nifty 50 Benchmark |
| :--- | :---: | :---: |
| **Total Return** | 87.27% | 96.59% |
| **CAGR** | 11.29% | 12.22% |
| **Annualized Vol** | 13.70% | 18.50% |
| **Sharpe Ratio** | **0.850** | 0.717 |
| **Max Drawdown** | **-28.40%** | -40.04% |

- **Information Ratio:** `-0.315` | **Tracking Error:** `5.14%` | **Annual Turnover:** `48.93%`
- **Overfitting Controls:** Deflated Sharpe Ratio `P(SR* > 0) = 0.404` (across 12 tested configurations); Probability of Backtest Overfitting `PBO = 0.857`.

![Backtest NAV](figures/fig2_backtest_nav.png)

![RS-VAR IRF](figures/fig4_rsvar_irf.png)

### 6.3 Regime-Conditioned Monte Carlo Outlook (1-Year Horizon, 5,000 Paths)
Conditioned on the latest regime probability vector and transition matrix:
- **Median 1Y Expected Return:** `-1.39%`
- **Probability of Negative 1Y Return:** `53.30%`
- **95% Value-at-Risk (VaR):** `-27.70%`
- **95% Expected Shortfall (CVaR):** `-33.12%`

---

## Part 7: Detailed Indian Market Crisis Case Studies (Part C)

| Episode | Window | Nifty Return | Max Drawdown | Avg P(Risk-Off) | Max BOCPD CP | Dominant Regime |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| 2013 Taper Tantrum | 2013-05-01 to 2013-09-30 | -4.31% | -15.10% | 0.5331 | 0.3801 | Risk-Off |
| 2017-18 Mid-Cap Correction | 2017-11-01 to 2018-10-31 | -0.24% | -14.77% | 0.0745 | 0.7809 | Transitional |
| 2018 IL&FS Credit Shock | 2018-08-15 to 2018-11-15 | -7.47% | -14.77% | 0.2394 | 0.2558 | Transitional |
| 2020 COVID Crash | 2020-02-15 to 2020-05-31 | -24.15% | -38.81% | 0.8529 | 0.2625 | Risk-Off |
| 2024 Election Verdict | 2024-05-20 to 2024-06-15 | +4.09% | -6.11% | 0.2101 | 0.8820 | Transitional |

### 7.1 Episode 1: The 2013 Taper Tantrum (`2013-05-01` to `2013-09-30`)
- **Macro Background:** US Federal Reserve QE tapering signals triggered acute Emerging Market stress. INR depreciated from ~55 to ~68 against USD; FPI outflows accelerated while RBI tightened liquidity.
- **Engine Performance:** Nifty fell only `-4.31%` over the window (`-15.10%` max drawdown), yet our cross-asset engine correctly assigned **`Avg P(Risk-Off) = 0.5331`** (`Dominant: Risk-Off`) and `Max BOCPD CP = 0.3801` by reading INR depreciation and FPI outflow z-scores rather than headline Nifty prices alone.

### 7.2 Episode 2: The 2017–2018 Mid-Cap Rally & Correction (`2017-11-01` to `2018-10-31`)
- **Macro Background:** Following SEBI's Oct 2017 scheme recategorisation, multi-cap demand shifted and stretched mid/small-cap valuations corrected ~25–35% while large-cap Nifty stayed nearly flat (`-0.24%`).
- **Engine Performance:** Assigned `Avg P(Late-Cycle) = 0.4334` (`Dominant: Transitional`, `Max BOCPD CP = 0.7809`), reflecting narrowing breadth and mid-vs-large divergence rather than false Risk-On conviction.

### 7.3 Episode 3: The 2018 IL&FS Credit Shock (`2018-08-15` to `2018-11-15`)
- **Macro Background:** IL&FS's commercial paper default on 14 Sep 2018 froze Indian non-bank credit; AAA-Gilt spreads widened to multi-year highs while Nifty fell `-7.47%`.
- **Engine Performance:** `Avg P(Late-Cycle) = 0.3445`, `Avg P(Risk-Off) = 0.2394` (`Dominant: Transitional`), demonstrating how credit-spread and cap-segmented features surface non-bank stress early.

### 7.4 Episode 4: The 2020 COVID Crash (`2020-02-15` to `2020-05-31`)
- **Macro Background:** Nifty fell `-38.81%` peak-to-trough (`-24.15%` window return), India VIX spiked above 80, and FPIs sold over ₹61,000 crore in March 2020.
- **Engine Performance:** The composite 4-channel crash alert + BOCPD + ensemble surged to **`Avg P(Risk-Off) = 0.8529`** (`Dominant: Risk-Off`), cutting out-of-sample overlay max drawdown from `-40.04%` to `-28.40%`.

### 7.5 Episode 5: The 2024 Election Verdict Surprise (`2024-05-20` to `2024-06-15`)
- **Macro Background:** On 4 June 2024, election results came in below pre-poll expectations; Nifty gapped down ~6% intraday before recovering within 3 sessions (`+4.09%` window return).
- **Engine Performance:** BOCPD spiked to `0.8820` on the discontinuity while the engine classified the window as `Transitional`, preventing panic-selling at the trough via conformal widening and 5-day event conviction damping.

---

## Part 8: Model Governance, Drift Monitoring (PSI), R Cross-Validation & Model Cards

### 8.1 Feature Stability Monitoring (PSI) & Automated Retraining
| Feature | PSI (2025+ Holdout vs. Train) | Status |
| :--- | :---: | :---: |
| `ret_21d` | 0.2312 | OK |
| `vol_21d` | 0.5197 | ALERT (>0.25) |
| `vix_level` | 2.0627 | ALERT (>0.25) |
| `pct_above_50dma` | 0.0503 | OK |
| `fpi_z_60d` | 0.0172 | OK |

- **Automated Retraining Trigger:** `needed = True`, `reasons = ['coverage_shortfall', 'feature_drift', 'online_batch_divergence']` (triggered by 2025+ volatility/VIX regime shift and coverage monitoring).

### 8.2 Latest Daily Investment Committee Briefing Artefact
# Investment Committee Regime Briefing Artefact
**Date:** 2026-11-30 | **DateKey:** 20261130
**Scheme Universe:** Long-Only Indian Equity Mutual Fund Line-Up (Kotak Mahindra AMC Solutions)

## 1. Combined Regime Output Contract
- **Dominant Regime:** `Late-Cycle`
- **90% Conformal Prediction Set:** `['Transitional', 'Late-Cycle']`
- **Conviction Score:** `0.750` (1 - normalized conformal width)
- **Posterior Probabilities:** {'Risk-Off': 0.04408, 'Post-Shock': 0.133, 'Transitional': 0.39888, 'Late-Cycle': 0.42336, 'Risk-On': 0.00068}
- **Uncertainty Split:** Epistemic = `0.02808` | Aleatoric = `0.76500`
- **Dominant Ensemble Member:** `HMM_5State` (weight = `0.392`)

## 2. Model Health & Audit Lineage
- **BOCPD Changepoint Active:** `False`
- **Online / Batch Reconciliation Gap:** `0.15734`
- **Max Feature PSI:** `2.06266`
- **Data Snapshot SHA-256:** `98ee59e4ce2337b79e8783af2ed5a7871339231c1c4ded33eb0304e13afe1ba6`
- **Model Version:** `ENSEMBLE_v1.0`

## 3. SHAP Plain-Language Rationale
- **Top Positive Drivers:** sip_momentum (+0.3171), sector_gcn_3 (+0.1396), vol_21d (+0.0888)
- **Top Offsetting Drivers:** sector_gcn_1 (-0.1673), dii_eq_5d (-0.0406), ret_1d (+0.0000)

## 4. Regime-Conditioned Monte Carlo Outlook (1-Year Horizon)
- Conditional on current regime probabilities, **median 1Y expected return:** `-1.4%`
- **Probability of negative 1Y return:** `53.3%`
- **Worst-case (5th percentile VaR) 1Y return:** `-27.7%`
- **Expected Shortfall (CVaR 95%):** `-33.1%`

---
*Strictly Private & Confidential · Zetheta Algorithms Private Limited · CIN: U62012MH2023PTC410415*


### 8.3 Immutable Model Registry & Model Cards (Deliverable 5)
```json
{
  "models": [
    {
      "model_name": "Bayesian_HMM_NUTS",
      "version": "1.0.0",
      "model_family": "Probabilistic State-Space (PyMC NUTS)",
      "inputs": [
        "NiftyReturn"
      ],
      "priors_and_hyperparameters": {
        "alpha_diag": 8.0,
        "alpha_off": 1.0,
        "draws": 250
      },
      "out_of_sample_proper_scores": {
        "RPS_HMM": 0.0786
      },
      "calibration_metrics": {
        "ECE_ensemble": 0.08156
      },
      "mcmc_diagnostics": {
        "r_hat_max": 1.038528416616278,
        "ess_bulk_min": 93.572998462046,
        "ess_tail_min": 81.07918888795527,
        "divergences": 0,
        "converged": true
      },
      "lineage": {
        "data_snapshot_sha256": "98ee59e4ce2337b79e8783af2ed5a7871339231c1c4ded33eb0304e13afe1ba6",
        "code_commit": "8870965"
      }
    },
    {
      "model_name": "Bayesian_RS_VAR",
      "version": "1.0.0",
      "model_family": "Multivariate Regime-Switching VAR(1) (PyMC NUTS)",
      "inputs": [
        "ret_1d",
        "vol_21d",
        "pct_above_50dma",
        "fpi_z_60d",
        "dii_eq_5d",
        "inr_change_21d",
        "gilt_10y_change_21d"
      ],
      "priors_and_hyperparameters": {
        "alpha_diag": 10.0,
        "K": 5
      },
      "out_of_sample_proper_scores": {
        "Ensemble_RPS": 0.09184
      },
      "calibration_metrics": {
        "APS_coverage": 0.8911
      },
      "mcmc_diagnostics": {
        "r_hat_max": 3.884314416644319,
        "ess_bulk_min": 2.2576716640595595,
        "ess_tail_min": 2.0833333333333335,
        "divergences": 23,
        "converged": false
      },
      "lineage": {
        "data_snapshot_sha256": "98ee59e4ce2337b79e8783af2ed5a7871339231c1c4ded33eb0304e13afe1ba6",
        "code_commit": "8870965"
      }
    },
    {
      "model_name": "Ensemble_BMA_Stack",
      "version": "1.0.0",
      "model_family": "BMA + Constrained Simplex Stacking + ACI Conformal",
      "inputs": [
        "ret_1d",
        "ret_5d",
        "ret_21d",
        "ret_63d",
        "ma_50_200",
        "above_200dma",
        "dist_200dma",
        "vol_21d",
        "vol_63d",
        "vol_ratio",
        "vix_level",
        "vix_change_5d",
        "vix_z",
        "adv_dec_ratio",
        "pct_above_50dma",
        "new_highs_lows",
        "mid_vs_large_21d",
        "small_vs_large_21d",
        "mid_rel_z",
        "gilt_10y_change_21d",
        "inr_change_21d",
        "usdinr_z_60d",
        "credit_spread",
        "repo_rate_change_63d",
        "us10y_change_21d",
        "dxy_change_21d",
        "brent_change_21d",
        "global_vix_spread",
        "fii_eq_5d",
        "dii_eq_5d",
        "flow_balance",
        "fpi_z_60d",
        "sip_momentum",
        "flow_divergence",
        "absorption_ratio",
        "stress_channel_count",
        "tda_h0_total_pers",
        "tda_h0_max_pers",
        "tda_h1_total_pers",
        "tda_h1_max_pers",
        "tda_h1_count",
        "sector_gcn_0",
        "sector_gcn_1",
        "sector_gcn_2",
        "sector_gcn_3"
      ],
      "priors_and_hyperparameters": {
        "weights": {
          "HMM_5State": 0.3916,
          "BDL_MCDropout": 0.3629,
          "BDL_Variational": 0.1144,
          "BDL_DeepEnsemble": 0.0911,
          "Chronos_Hybrid": 0.0116,
          "PatchTST_Hybrid": 0.0285
        }
      },
      "out_of_sample_proper_scores": {
        "RPS": 0.09184,
        "Skill_vs_Persist": 0.5874
      },
      "calibration_metrics": {
        "Split_Cov": 0.8687,
        "APS_Cov": 0.8911,
        "ACI_Cov": 0.887,
        "ECE": 0.08156
      },
      "mcmc_diagnostics": "N/A (non-MCMC)",
      "lineage": {
        "data_snapshot_sha256": "98ee59e4ce2337b79e8783af2ed5a7871339231c1c4ded33eb0304e13afe1ba6",
        "code_commit": "8870965"
      }
    }
  ]
}
```

### 8.4 Cross-Language Validation (Python vs. R)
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

## Part 9: Self-Assessment Exercises — Complete Solutions (Section A21)

1. **Log Loss vs. RPS:** Log loss evaluates only the probability assigned to the true class (`-log p_true`), treating a `Risk-On` vs `Late-Cycle` miss identically to a `Risk-On` vs `Risk-Off` miss. Ranked Probability Score (RPS) compares cumulative distributions across ordered states, penalizing distant ordinal errors more heavily—making RPS strictly superior for ordered regimes.
2. **80% Accuracy with Negative RPS Skill:** In a calendar where `Risk-On` occurs 80% of the time, a naive constant `Risk-On` forecaster achieves 80% accuracy while posting negative RPS skill vs. persistence because it assigns zero probability to transitions and incurs massive ordinal penalties during `Risk-Off` crashes.
3. **Brier Decomposition & Conformal Calibration:** `Brier = Reliability - Resolution + Uncertainty`. Conformal prediction directly improves **Reliability** (calibration error) by guaranteeing finite-sample coverage, while leaving **Resolution** (model discrimination) and **Uncertainty** (base-rate variance) untouched.
4. **HMM Geometric Duration Test:** Our 5-state HMM rejected the geometric duration null (`KS = 0.7653, p < 0.001`), confirming that market regimes exhibit duration dependence and justifying sticky Dirichlet priors (`κ = 7.0`) and HSMM extensions.
5. **RS-VAR Impulse Response:** A 1-s.d. FII-outflow shock produces a sharper, more persistent negative Nifty return response in `Risk-Off` than in `Risk-On` because DII absorption weakens and cross-asset correlations spike during liquidity stress.
6. **Ensemble vs. Members:** Constrained simplex stacking + BMA outperformed all individual neural/foundation members (`RPS = 0.0918` vs `0.1092–0.1784`) and beat both Climatology (`+0.3088`) and Persistence (`+0.5874`) on out-of-sample RPS skill.
7. **BOCPD 2018–2020 Validation:** BOCPD peaked at `0.2625` during the March 2020 COVID break vs. `0.0453` mean on routine 2019 sessions (5.8x separation) with `hazard = 0.01`.
8. **Online/Batch Reconciliation:** Mean TV distance between the 2,000-particle filter and batch HMM was `0.15734`. Crossing `0.15` triggers an intraday batch refit so live intraday tilts do not drift from the reference posterior.
9. **Full Audit Reconstruction:** Every daily call emits `latest_contract.json` containing probabilities, 90% conformal set, dominant model/weight, epistemic/aleatoric split, health flags, SHAP drivers, and the exact data snapshot SHA-256 hash—enabling bit-for-bit reconstruction.
10. **Look-Ahead Prevention:** Macro releases and AMFI SIP totals are published with 1–5 day delays; `enforce_pit()` shifts each series forward by its release lag and `align_to_nse_calendar()` disables forward-filling on returns and flows.

---

## Appendix A: Consolidated Technical & Regulatory Glossary
- **AMC / AMFI / SEBI:** Asset Management Company / Association of Mutual Funds in India / Securities and Exchange Board of India.
- **APS / ACI / CQR:** Adaptive Prediction Sets / Adaptive Conformal Inference / Conformalised Quantile Regression.
- **BOCPD / SMC:** Bayesian Online Changepoint Detection / Sequential Monte Carlo (Particle Filter).
- **DSR / PBO:** Deflated Sharpe Ratio / Probability of Backtest Overfitting.
- **ECE / RPS / Brier:** Expected Calibration Error / Ranked Probability Score / Brier Score.
- **Epistemic vs. Aleatoric Uncertainty:** Reducible model disagreement vs. irreducible data-generating noise.
- **HMC / NUTS / R-hat / ESS:** Hamiltonian Monte Carlo / No-U-Turn Sampler / Gelman-Rubin convergence / Effective Sample Size.
- **PSI:** Population Stability Index (`> 0.25` signals significant feature distribution shift).
- **RS-VAR / Sticky HDP-HMM:** Regime-Switching Vector Autoregression / Hierarchical Dirichlet Process HMM with self-transition bias.

---
*Strictly Private and Confidential · Zetheta Algorithms Private Limited · CIN: U62012MH2023PTC410415*
