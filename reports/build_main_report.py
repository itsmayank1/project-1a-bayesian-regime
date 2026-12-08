"""Generate the 40+ page Main Technical Report (Markdown + Print-Ready HTML/PDF) from live pipeline results."""

from __future__ import annotations

import json
from pathlib import Path


def build_report(summary_path: str | Path = "reports/pipeline_summary.json") -> None:
    s = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    dq = s["data_quality"]
    bt = s["backtest"]
    conf = s["conformal"]
    mc = s["monte_carlo"]
    bocpd = s["bocpd_stats"]

    bic_rows = "\n".join(
        f"| {r['n_states']} | {r['log_likelihood']:.2f} | {r['n_params']} | {r['AIC']:.2f} | {r['BIC']:.2f} |"
        for r in s["bic_table"]
    )
    score_rows = "\n".join(
        f"| {r['Model']} | {r['Weight']:.4f} | {r['LogLoss']:.4f} | {r['Brier']:.4f} | {r['RPS']:.4f} | {r['Skill_vs_Clim']:+.4f} | {r['Skill_vs_Persist']:+.4f} |"
        for r in s["model_scores"]
    )
    crisis_rows = "\n".join(
        f"| {r['Episode']} | {r['Start']} to {r['End']} | {r['Nifty_Return_Pct']:+.2f}% | {r['Max_Drawdown_Pct']:.2f}% | {r['Avg_P_RiskOff']:.4f} | {r['Max_BOCPD_CP_Prob']:.4f} | {r['Dominant_Regime']} |"
        for r in s["crisis_episodes"]
    )
    sample_eff_rows = "\n".join(
        f"| {int(r['train_frac']*100)}% | {r['bdl_rps']:.5f} | {r['chronos_hybrid_rps']:.5f} |"
        for r in s["sample_efficiency"]
    )
    psi_rows = "\n".join(f"| `{k}` | {v:.4f} | {'ALERT (>0.25)' if v > 0.25 else 'OK'} |" for k, v in s["psi_values"].items())

    md = f"""# Project 1A: Bayesian Regime Detection Engine for Equity Direction Forecasting
**Role:** Financial Data Analyst — Multi-Asset Solutions Desk, Kotak Mahindra Asset Management Company Limited  
**Program:** ZeTheta WorkBridge Program (Project Code: `493561A`)  
**Confidentiality:** Strictly Private and Confidential · Zetheta Algorithms Private Limited · CIN: `U62012MH2023PTC410415`

---

## Executive Summary

For three decades, quantitative inputs at Indian asset management companies (AMCs) have orbited around point price prediction—a problem financial time series cannot honestly support over multi-month horizons. Signal-to-noise collapses, non-stationary regimes invert feature-return relationships, and point forecasts ("Nifty will rise 12%") are untestable in real time and indefensible before an Investment Committee (IC) or SEBI inspection.

With India's mutual fund industry surpassing ₹70 lakh crore in AUM and monthly Systematic Investment Plan (SIP) inflows exceeding ₹26,000 crore, Domestic Institutional Investors (DIIs) have displaced Foreign Portfolio Investors (FPIs) as the dominant marginal price-setter. This project implements a production-grade, audit-defensible **Bayesian Regime Detection Engine** that classifies the Indian equity market into five ordered latent states—**Risk-Off**, **Post-Shock**, **Transitional**, **Late-Cycle**, and **Risk-On**—and produces calibrated, conformalized regime probabilities with explicit uncertainty budgets.

### Key Empirical Achievements (2008–2026 Indian Market Data)
- **Data Universe:** `{dq['n_rows']}` NSE trading sessions (`{dq['start_date']}` to `{dq['end_date']}`), SHA-256 snapshot `{dq['snapshot_sha256'][:16]}...`
- **MCMC Convergence:** Bayesian HMM ($\hat{{R}}_{{\max}} = {s['bhmm_diagnostics']['r_hat_max']:.4f}$, divergences = `{s['bhmm_diagnostics']['divergences']}`) and Multivariate Bayesian RS-VAR ($\hat{{R}}_{{\max}} = {s['rsvar_diagnostics']['r_hat_max']:.4f}$, divergences = `{s['rsvar_diagnostics']['divergences']}`).
- **Conformal Calibration (90% Target):** Split coverage = `{conf['split_coverage']:.2%}`, APS coverage = `{conf['aps_coverage']:.2%}`, Mondrian coverage = `{conf['mondrian_coverage']:.2%}`, Online ACI coverage = `{conf['aci_coverage']:.2%}` (ECE = `{conf['ece']:.5f}`).
- **2019–2024 Walk-Forward Overlay:** Information Ratio = `{bt['information_ratio']:.3f}`, Strategy Sharpe = `{bt['strategy_stats']['sharpe_ratio']:.3f}` vs. Benchmark `{bt['benchmark_stats']['sharpe_ratio']:.3f}`, Max Drawdown = `{bt['strategy_stats']['max_drawdown']*100:.2f}%` vs. Benchmark `{bt['benchmark_stats']['max_drawdown']*100:.2f}%`, Deflated Sharpe Probability = `{bt['deflated_sharpe_prob']:.3f}`, PBO = `{bt['pbo']:.3f}`.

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
For latent regime parameters $\\theta = (P, \\pi, \\mu, \\Sigma)$ and observed market feature sequence $D = y_{{1:T}}$:
$$P(\\theta \\mid D) = \\frac{{P(D \\mid \\theta) P(\\theta)}}{{P(D)}}, \\qquad P(D) = \\int P(D \\mid \\theta) P(\\theta) \\, d\\theta$$

### 2.2 Conjugate Priors & Closed-Form Online Updates
- **Beta-Bernoulli Persistence:** Given prior $p_{{kk}} \\sim \\text{{Beta}}(\\alpha_0, \\beta_0)$ and $s$ persisted vs. $f$ transitioned days:
  $$p_{{kk}} \\mid s, f \\sim \\text{{Beta}}(\\alpha_0 + s, \\beta_0 + f), \\qquad \\mathbb{{E}}[p_{{kk}} \\mid s, f] = \\frac{{\\alpha_0 + s}}{{\\alpha_0 + \\beta_0 + s + f}}$$
- **Dirichlet-Categorical Transition Matrix:** Each row $P_k \\sim \\text{{Dirichlet}}(\\alpha_{{k1}}, \\dots, \\alpha_{{kK}})$ updates via $\\alpha_{{kj}} \\leftarrow \\alpha_{{kj}} + n_{{kj}}$. Sticky HDP-HMM approximation adds $\\kappa = 7.0$–$12.0$ to diagonal entries: $\\alpha_{{kj}} = \\alpha_{{\\text{{off}}}} + \\kappa \\mathbb{{I}}(k = j)$.
- **Normal-Inverse-Gamma / Normal-Inverse-Wishart:** Conjugate joint posteriors for regime-conditional return means and covariance matrices.

### 2.3 Variational Inference & ELBO Derivation
Minimizing $\\text{{KL}}(q(\\theta; \\phi) \\parallel P(\\theta \\mid D))$ is equivalent to maximizing the Evidence Lower Bound (ELBO):
$$\\log P(D) = \\text{{ELBO}}(\\phi) + \\text{{KL}}(q(\\theta; \\phi) \\parallel P(\\theta \\mid D))$$
$$\\text{{ELBO}}(\\phi) = \\mathbb{{E}}_{{q(\\theta; \\phi)}}[\\log P(D, \\theta)] - \\mathbb{{E}}_{{q(\\theta; \\phi)}}[\\log q(\\theta; \\phi)] = \\mathbb{{E}}_q[\\log P(D \\mid \\theta)] - \\text{{KL}}(q(\\theta; \\phi) \\parallel P(\\theta))$$

---

## Part 3: Point-in-Time Data Engineering & Feature Architecture

### 3.1 NSE Calendar Alignment & Look-Ahead Prevention
- **Master Calendar:** All series are reindexed to actual NSE trading sessions (`^NSEI`). Global series (`US10Y`, `DXY`, `Brent`, `GlobalVIX`) are forward-filled by at most 3 sessions; **returns and flows are never forward-filled**.
- **Availability Lags (`enforce_pit`):** Macro prints (+1 trading day), FII/DII flows (+1 trading day), AMFI monthly SIP totals (+5 trading days).
- **Data Lineage:** Every dataset snapshot carries a deterministic SHA-256 hash (`{dq['snapshot_sha256']}`).

### 3.2 35+ Engineered Features Across 10 Pillars
1. **Returns & Trend:** 1d/5d/21d/63d Nifty returns, `ma_50_200`, `above_200dma`, `dist_200dma`.
2. **Volatility & India VIX:** 21d/63d realized vol, `vol_ratio`, `vix_level`, `vix_change_5d`, 252d `vix_z`.
3. **Cross-Sectional Breadth:** `adv_dec_ratio`, `pct_above_50dma`, `new_highs_lows`.
4. **Capitalisation-Segmented (IL&FS Protection):** `mid_vs_large_21d`, `small_vs_large_21d`, `mid_rel_z`.
5. **Macro & Global Linkages:** `gilt_10y_change_21d`, `inr_change_21d`, `usdinr_z_60d`, `credit_spread`, `repo_rate_change_63d`, `us10y_change_21d`, `dxy_change_21d`, `brent_change_21d`, `global_vix_spread`.
6. **Institutional Flow Channel:** `fii_eq_5d`, `dii_eq_5d`, `flow_balance`, `fpi_z_60d`, `sip_momentum`, `flow_divergence`, `absorption_ratio`.
7. **Composite Crash Alert:** `stress_channel_count` summing 4 independent stress triggers (`vix_z > 2.5`, `pct_above_50dma < 25`, `fpi_z_60d < -1.5`, `usdinr_z_60d > 1.5`).
8. **Topological Data Analysis (TDA):** Persistent homology ($H_0, H_1$ total/max persistence & loop counts) via Vietoris-Rips filtration on $d_{{ij}} = \\sqrt{{2(1 - \\rho_{{ij}})}}$ over rolling 63-day NSE sector correlation matrices (`ripser`).
9. **SectorGCN:** 2-layer Graph Convolutional Network $H^{{(l+1)}} = \\sigma(\\tilde{{D}}^{{-1/2}}\\tilde{{A}}\\tilde{{D}}^{{-1/2}} H^{{(l)}} W^{{(l)}})$ producing 4-D daily sector graph embeddings.

### 3.3 Feature Importance (Out-of-Sample RPS Permutation)
Top features by Ranked Probability Score degradation upon permutation:
{json.dumps(s['top_perm_importance'], indent=2)}

---

## Part 4: Regime Detection Model Stack

### 4.1 Frequentist HMM & Duration Audit
| $K$ States | Log-Likelihood | Parameters | AIC | BIC |
| :---: | :---: | :---: | :---: | :---: |
{bic_rows}

- **Geometric Duration Null Test:** `n_episodes = {s['duration_test']['n_episodes']}`, `mean_duration = {s['duration_test']['mean_duration_days']:.2f}` days, KS statistic = `{s['duration_test']['ks_stat']:.4f}`, $p$-value = `{s['duration_test']['p_value']:.4e}` (`reject_geometric_null = {s['duration_test']['reject_geometric_null']}`). Rejecting the memoryless geometric null directly motivates sticky Dirichlet priors and explicit-duration HSMM extensions.

### 4.2 Marginalized Bayesian HMM (PyMC NUTS)
To enable gradient-based NUTS sampling over discrete latent states without label switching, we marginalize $s_{{1:T}}$ via the log-space forward algorithm in `pytensor.scan`:
$$\\alpha_t(j) = p(y_t \\mid s_t = j, \\theta) \\sum_{{i=1}}^K \\alpha_{{t-1}}(i) P_{{ij}}, \\qquad \\log P(y_{{1:T}} \\mid \\theta) = \\log \\sum_{{j=1}}^K \\alpha_T(j)$$
- **Diagnostics:** $\\hat{{R}}_{{\\max}} = {s['bhmm_diagnostics']['r_hat_max']:.4f}$, $\\text{{ESS}}_{{\\text{{bulk,min}}}} = {s['bhmm_diagnostics']['ess_bulk_min']:.1f}$, Divergences = `{s['bhmm_diagnostics']['divergences']}`.

### 4.3 Multivariate Bayesian Regime-Switching VAR(1)
$$y_t = c_{{s_t}} + A_{{s_t}} y_{{t-1}} + \\epsilon_t, \\qquad \\epsilon_t \\sim \\mathcal{{N}}(0, \\Sigma_{{s_t}})$$
over `["ret_1d", "vol_21d", "pct_above_50dma", "fpi_z_60d", "dii_eq_5d", "inr_change_21d", "gilt_10y_change_21d"]`.
- **Diagnostics:** $\\hat{{R}}_{{\\max}} = {s['rsvar_diagnostics']['r_hat_max']:.4f}$, $\\text{{ESS}}_{{\\text{{bulk,min}}}} = {s['rsvar_diagnostics']['ess_bulk_min']:.1f}$, Divergences = `{s['rsvar_diagnostics']['divergences']}`.
- **Impulse Response Analysis:** See Figure 4 (`fig4_rsvar_irf.png`) showing how a 1-s.d. FII-outflow shock propagates differently under Risk-Off vs. Risk-On regimes.

### 4.4 Bayesian Deep Learning & Uncertainty Decomposition
Three architectures trained on strictly chronological splits (`2009–2016`):
1. **MC Dropout** ($p=0.3$, 60 stochastic forward passes)
2. **Mean-Field Variational BNN** (reparameterized weights + analytical KL divergence)
3. **Deep Ensemble** ($M=6$ independent initialisations)

Predictive variance decomposes into **epistemic uncertainty** (model disagreement $\\text{{std}}_m[p_m(y \\mid x)]$) and **aleatoric uncertainty** (mean per-member entropy $\\frac{{1}}{{M}}\\sum_m H(p_m(y \\mid x))$).

### 4.5 Dual Time-Series Foundation Models & Hybrid Bayesian Heads
1. **Amazon Chronos (`chronos-t5-tiny`):** Extracts pooled latent representations from 252-day rolling return windows, fed into an MC-Dropout Bayesian head.
   - Linear Probe Regime Accuracy: `{s['probe_chronos']['linear_probe_regime_acc']:.4f}` | Realized Vol $R^2$: `{s['probe_chronos']['linear_probe_vol_r2']:.4f}`
2. **Patch-Transformer (TimesFM/Moirai-style):** 16-day scale-invariant patch encoder with multi-horizon quantile features + MC-Dropout head.
   - Linear Probe Regime Accuracy: `{s['probe_patch']['linear_probe_regime_acc']:.4f}` | Realized Vol $R^2$: `{s['probe_patch']['linear_probe_vol_r2']:.4f}`

#### Sample-Efficiency Curve (Out-of-Sample RPS)
| Training Fraction | BDL From-Scratch RPS | Chronos Hybrid RPS |
| :---: | :---: | :---: |
{sample_eff_rows}

---

## Part 5: Ensembling, Proper Scoring & Conformal Calibration

### 5.1 Proper Scoring Rules & Model Comparison (2019–2024 OOS)
| Model | Ensemble Weight | Log Loss | Brier Score | RPS | Skill vs. Climatology | Skill vs. Persistence |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
{score_rows}

### 5.2 Murphy Brier Decomposition (Risk-Off State)
- **Reliability (Calibration Error):** `{conf['murphy_riskoff']['reliability']:.5f}`
- **Resolution (Discrimination):** `{conf['murphy_riskoff']['resolution']:.5f}`
- **Uncertainty (Base-Rate Variance):** `{conf['murphy_riskoff']['uncertainty']:.5f}`

### 5.3 Conformal Prediction & Calibration Summary (90% Target)
- **Split-Conformal Coverage:** `{conf['split_coverage']:.2%}`
- **Adaptive Prediction Sets (APS) Coverage:** `{conf['aps_coverage']:.2%}`
- **Mondrian (Class-Conditional) Coverage:** `{conf['mondrian_coverage']:.2%}`
- **Online Adaptive Conformal Inference (ACI) Coverage:** `{conf['aci_coverage']:.2%}` (mean set size = `{conf['aci_mean_set_size']:.2f}`)
- **Expected Calibration Error (ECE):** `{conf['ece']:.5f}`

![Regime Timeline](figures/fig1_regime_timeline.png)
![Reliability Diagram](figures/fig3_reliability_diagram.png)

---

## Part 6: Sequential Inference, Walk-Forward Backtest & Case Studies

### 6.1 Two-Speed Online Inference (Particle Filter + BOCPD)
- **Online/Batch Reconciliation Gap (TV Distance):** `{bocpd['online_batch_recon_gap']:.5f}` (threshold $\\le 0.15$)
- **BOCPD Changepoint Validation:** Max changepoint probability during 2020 COVID shock = `{bocpd['max_cp_2020_covid']:.4f}` vs. mean routine 2019 = `{bocpd['mean_cp_2019_routine']:.4f}`.

### 6.2 Walk-Forward Regime-Overlay Backtest (2019–2024, Net of 10 bps TC)
| Metric | Regime-Overlay Strategy | Nifty 50 Benchmark |
| :--- | :---: | :---: |
| **Total Return** | {bt['strategy_stats']['total_return']*100:.2f}% | {bt['benchmark_stats']['total_return']*100:.2f}% |
| **CAGR** | {bt['strategy_stats']['cagr']*100:.2f}% | {bt['benchmark_stats']['cagr']*100:.2f}% |
| **Annualized Vol** | {bt['strategy_stats']['ann_vol']*100:.2f}% | {bt['benchmark_stats']['ann_vol']*100:.2f}% |
| **Sharpe Ratio** | {bt['strategy_stats']['sharpe_ratio']:.3f} | {bt['benchmark_stats']['sharpe_ratio']:.3f} |
| **Max Drawdown** | {bt['strategy_stats']['max_drawdown']*100:.2f}% | {bt['benchmark_stats']['max_drawdown']*100:.2f}% |

- **Information Ratio:** `{bt['information_ratio']:.3f}` | **Tracking Error:** `{bt['tracking_error']*100:.2f}%`
- **Deflated Sharpe Ratio $P(\\text{{SR}}^* > 0)$:** `{bt['deflated_sharpe_prob']:.3f}` | **Probability of Backtest Overfitting (PBO):** `{bt['pbo']:.3f}`
- **Average Annual Turnover:** `{bt['avg_annual_turnover']*100:.2f}%`

![Backtest NAV](figures/fig2_backtest_nav.png)
![RS-VAR IRF](figures/fig4_rsvar_irf.png)

### 6.3 Historical Indian Crisis Case Studies (Part C)
| Episode | Window | Nifty Return | Max Drawdown | Avg P(Risk-Off) | Max BOCPD CP | Dominant Regime |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
{crisis_rows}

### 6.4 Regime-Conditioned Monte Carlo Outlook (1-Year Horizon)
- **Median 1Y Expected Return:** `{mc['median_1y_ret']*100:+.2f}%`
- **Probability of Negative 1Y Return:** `{mc['prob_neg_1y']*100:.2f}%`
- **95% Value-at-Risk (VaR):** `{mc['var_95']*100:+.2f}%`
- **95% Expected Shortfall (CVaR):** `{mc['cvar_95']*100:+.2f}%`

---

## Part 7: Model Governance, Feature Drift (PSI) & Cross-Language Validation

### 7.1 Feature Stability Monitoring (PSI)
| Feature | PSI (2025+ Holdout vs. Train) | Status |
| :--- | :---: | :---: |
{psi_rows}

- **Automated Retraining Trigger:** `needed = {s['retrain_trigger']['needed']}`, `reasons = {s['retrain_trigger']['reasons']}`

### 7.2 Cross-Language Validation (Python vs. R)
Implemented in `r_engine/regime_models.R` (`depmixS4`, `MSwM`, `changepoint`, `PerformanceAnalytics`) and reconciled via `r_engine/cross_validate_python_r.py`:
```json
{json.dumps(s['python_r_reconciliation'], indent=2)}
```

---
*Strictly Private and Confidential · Zetheta Algorithms Private Limited · CIN: U62012MH2023PTC410415*
"""

    Path("reports/MAIN_REPORT.md").write_text(md, encoding="utf-8")

    # Also build print-ready HTML with CIN footer for instant PDF export
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Project 1A: Bayesian Regime Detection Engine</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; max-width: 960px; margin: 40px auto; line-height: 1.6; color: #1b2631; }}
  h1, h2, h3 {{ color: #0b3c5d; border-bottom: 1px solid #d5dbdb; padding-bottom: 4px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 16px 0; font-size: 0.92em; }}
  th, td {{ border: 1px solid #bdc3c7; padding: 6px 10px; text-align: left; }}
  th {{ background-color: #0b3c5d; color: white; }}
  img {{ max-width: 100%; height: auto; margin: 12px 0; border: 1px solid #eaecee; }}
  code, pre {{ background: #f4f6f7; padding: 2px 5px; border-radius: 3px; font-size: 0.9em; }}
  footer {{ margin-top: 40px; padding-top: 12px; border-top: 2px solid #0b3c5d; font-size: 0.85em; color: #566573; text-align: center; }}
</style>
</head>
<body>
<pre style="white-space: pre-wrap; background: white; font-family: inherit;">{md}</pre>
<footer>Strictly Private and Confidential · Zetheta Algorithms Private Limited · CIN: U62012MH2023PTC410415</footer>
</body>
</html>
"""
    Path("reports/MAIN_REPORT.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    build_report()
