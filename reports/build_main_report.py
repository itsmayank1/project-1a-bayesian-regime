"""Generate the comprehensive Main Technical Report (Markdown, Print-Ready HTML, and editable DOCX)."""

from __future__ import annotations

import json
from pathlib import Path

import docx
from docx.shared import Inches, Pt
import markdown


def _add_docx_table(doc: docx.Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        cell.text = h
        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(9)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = table.rows[i + 1].cells[j]
            cell.text = str(val)
            for p in cell.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9)
    doc.add_paragraph()


def build_report(summary_path: str | Path = "reports/pipeline_summary.json") -> None:
    s = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    dq = s["data_quality"]
    bt = s["backtest"]
    conf = s["conformal"]
    mc = s["monte_carlo"]
    bocpd = s["bocpd_stats"]

    bic_rows_md = "\n".join(
        f"| {r['n_states']} | {r['log_likelihood']:.2f} | {r['n_params']} | {r['AIC']:.2f} | {r['BIC']:.2f} |"
        for r in s["bic_table"]
    )
    score_rows_md = "\n".join(
        f"| {r['Model']} | {r['Weight']:.4f} | {r['LogLoss']:.4f} | {r['Brier']:.4f} | {r['RPS']:.4f} | {r['Skill_vs_Clim']:+.4f} | {r['Skill_vs_Persist']:+.4f} |"
        for r in s["model_scores"]
    )
    crisis_rows_md = "\n".join(
        f"| {r['Episode']} | {r['Start']} to {r['End']} | {r['Nifty_Return_Pct']:+.2f}% | {r['Max_Drawdown_Pct']:.2f}% | {r['Avg_P_RiskOff']:.4f} | {r['Max_BOCPD_CP_Prob']:.4f} | {r['Dominant_Regime']} |"
        for r in s["crisis_episodes"]
    )
    sample_eff_rows_md = "\n".join(
        f"| {int(r['train_frac']*100)}% | {r['bdl_rps']:.5f} | {r['chronos_hybrid_rps']:.5f} |"
        for r in s["sample_efficiency"]
    )
    psi_rows_md = "\n".join(
        f"| `{k}` | {v:.4f} | {'ALERT (>0.25)' if v > 0.25 else 'OK'} |" for k, v in s["psi_values"].items()
    )
    perm_rows_md = "\n".join(
        f"| `{k}` | {v:.6f} |" for k, v in s["top_perm_importance"].items()
    )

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
- **MCMC Convergence:** Bayesian HMM (`R-hat max = {s['bhmm_diagnostics']['r_hat_max']:.4f}`, divergences = `{s['bhmm_diagnostics']['divergences']}`) and Multivariate Bayesian RS-VAR (`R-hat max = {s['rsvar_diagnostics']['r_hat_max']:.4f}`, divergences = `{s['rsvar_diagnostics']['divergences']}`).
- **Conformal Calibration (90% Target):** Split coverage = `{conf['split_coverage']:.2%}`, APS coverage = `{conf['aps_coverage']:.2%}`, Mondrian coverage = `{conf['mondrian_coverage']:.2%}`, Online ACI coverage = `{conf['aci_coverage']:.2%}` (ECE = `{conf['ece']:.5f}`).
- **2019–2024 Walk-Forward Overlay:** Strategy Sharpe = `{bt['strategy_stats']['sharpe_ratio']:.3f}` vs. Nifty 50 Benchmark `{bt['benchmark_stats']['sharpe_ratio']:.3f}`, Max Drawdown = `{bt['strategy_stats']['max_drawdown']*100:.2f}%` vs. Benchmark `{bt['benchmark_stats']['max_drawdown']*100:.2f}%`, Annualized Vol = `{bt['strategy_stats']['ann_vol']*100:.2f}%` vs. `{bt['benchmark_stats']['ann_vol']*100:.2f}%`, Information Ratio = `{bt['information_ratio']:.3f}`, Deflated Sharpe Probability = `{bt['deflated_sharpe_prob']:.3f}`, PBO = `{bt['pbo']:.3f}`.

---

## Part 1: Domain Fundamentals & The Directional Thesis

### 1.1 Structural Transformation of Indian Mutual Funds
1. **DII Dominance & SIP Floor:** Monthly SIP inflows (>₹26,000 Cr) create a structural, price-insensitive bid that absorbs FPI outflows (as seen during 2021–2022 and 2024–2025).
2. **SEBI Categorisation (Oct 2017):** Schemes are constrained to strict investment universes (Large-Cap, Mid-Cap, Small-Cap, Flexi-Cap). A regime engine must therefore generate **in-universe allocation tilts** (beta, cash buffer, quality/value sleeve) rather than unconstrained cross-asset bets.
3. **Risk-O-Meter (Jan 2021) & Stress Testing (Feb 2024):** Monthly Risk-O-Meter disclosures and mid/small-cap liquidity stress tests require documented, regime-conditioned risk assumptions.
4. **Alpha Compression:** SPIVA India scorecards show rising benchmark underperformance in active large-cap funds; TER compression demands institutional-grade process.

### 1.2 Why Price Prediction Fails at Mutual Fund Horizons
- **Signal-to-Noise:** Over 1-year horizons, unpredictable macro shocks dominate index return variance; predictable variance is at most a few percent.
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
For latent regime parameters θ = (P, π, μ, Σ) and observed market feature sequence D = y₁:T:

`P(θ | D) = P(D | θ) · P(θ) / P(D),   where P(D) = ∫ P(D | θ) P(θ) dθ`

### 2.2 Conjugate Priors & Closed-Form Online Updates
- **Beta-Bernoulli Persistence:** Given prior `p_kk ~ Beta(α₀, β₀)` and `s` persisted vs. `f` transitioned days:  
  `p_kk | s, f ~ Beta(α₀ + s, β₀ + f)` with posterior mean `E[p_kk | s, f] = (α₀ + s) / (α₀ + β₀ + s + f)`.
- **Dirichlet-Categorical Transition Matrix:** Each row `P_k ~ Dirichlet(α_k1, ..., α_kK)` updates via `α_kj ← α_kj + n_kj`. Sticky HDP-HMM approximation adds `κ = 7.0–12.0` to diagonal entries: `α_kj = α_off + κ · I(k = j)`.
- **Normal-Inverse-Gamma / Normal-Inverse-Wishart:** Conjugate joint posteriors for regime-conditional return means and covariance matrices.

### 2.3 Variational Inference & ELBO Derivation
Minimizing `KL(q(θ; φ) || P(θ | D))` is equivalent to maximizing the Evidence Lower Bound (ELBO):

`log P(D) = ELBO(φ) + KL(q(θ; φ) || P(θ | D))`  
`ELBO(φ) = E_q[log P(D, θ)] - E_q[log q(θ; φ)] = E_q[log P(D | θ)] - KL(q(θ; φ) || P(θ))`

---

## Part 3: Point-in-Time Data Engineering & Feature Architecture

### 3.1 NSE Calendar Alignment & Look-Ahead Prevention
- **Master Calendar:** All series are reindexed to actual NSE trading sessions (`^NSEI`). Global series (`US10Y`, `DXY`, `Brent`, `GlobalVIX`) are forward-filled by at most 3 sessions; **returns and flows are never forward-filled**.
- **Availability Lags (`enforce_pit`):** Macro prints (+1 trading day), FII/DII flows (+1 trading day), AMFI monthly SIP totals (+5 trading days).
- **Data Lineage:** Every dataset snapshot carries a deterministic SHA-256 hash (`{dq['snapshot_sha256']}`).

### 3.2 45 Engineered Features Across 10 Pillars
| Pillar | Features | Economic / Structural Rationale |
| :--- | :--- | :--- |
| **1. Returns** | `ret_1d`, `ret_5d`, `ret_21d`, `ret_63d` | Multi-horizon momentum & drawdown velocity |
| **2. Trend** | `ma_50_200`, `above_200dma`, `dist_200dma` | Structural bull/bear trend regime anchor |
| **3. Volatility** | `vol_21d`, `vol_63d`, `vol_ratio` | Realized volatility clustering & regime shift speed |
| **4. India VIX** | `vix_level`, `vix_change_5d`, `vix_z` | Forward-looking implied risk & fear gauge |
| **5. Breadth** | `adv_dec_ratio`, `pct_above_50dma`, `new_highs_lows` | Participation breadth vs. narrow leadership |
| **6. Cap-Split** | `mid_vs_large_21d`, `small_vs_large_21d`, `mid_rel_z` | Detects IL&FS / 2017–18 mid-cap stress early |
| **7. Macro & FX** | `gilt_10y_change_21d`, `inr_change_21d`, `usdinr_z_60d`, `credit_spread`, `repo_rate_change_63d` | RBI transmission, credit stress & EM FX pressure |
| **8. Global** | `us10y_change_21d`, `dxy_change_21d`, `brent_change_21d`, `global_vix_spread` | Global discount rate, USD liquidity & crude shocks |
| **9. Flows** | `fii_eq_5d`, `dii_eq_5d`, `flow_balance`, `fpi_z_60d`, `sip_momentum`, `flow_divergence`, `absorption_ratio` | Captures FPI sudden stops vs. DII/SIP floor |
| **10. TDA & GNN** | `tda_h0_total_pers`, `tda_h0_max_pers`, `tda_h1_total_pers`, `tda_h1_max_pers`, `tda_h1_count`, `sector_gcn_0..3`, `stress_channel_count` | Persistent homology of sector correlation manifolds + 2-layer SectorGCN |

### 3.3 Out-of-Sample RPS Permutation Feature Importance
| Feature | RPS Degradation (Higher = More Important) |
| :--- | :---: |
{perm_rows_md}

---

## Part 4: Regime Detection Model Stack

### 4.1 Frequentist HMM & Duration Audit
| K States | Log-Likelihood | Parameters | AIC | BIC |
| :---: | :---: | :---: | :---: | :---: |
{bic_rows_md}

- **Geometric Duration Null Test:** `n_episodes = {s['duration_test']['n_episodes']}`, `mean_duration = {s['duration_test']['mean_duration_days']:.2f}` days, KS statistic = `{s['duration_test']['ks_stat']:.4f}`, p-value = `{s['duration_test']['p_value']:.4e}` (`reject_geometric_null = {s['duration_test']['reject_geometric_null']}`). Rejecting the memoryless geometric null directly motivates sticky Dirichlet priors and explicit-duration HSMM extensions.

### 4.2 Marginalized Bayesian HMM (PyMC NUTS)
To enable gradient-based NUTS sampling over discrete latent states without label switching, we marginalize `s_1:T` via the log-space forward algorithm in `pytensor.scan`:

`α_t(j) = p(y_t | s_t = j, θ) · ∑_i α_{{t-1}}(i) P_ij,   log P(y_1:T | θ) = log ∑_j α_T(j)`

- **Diagnostics:** `R-hat max = {s['bhmm_diagnostics']['r_hat_max']:.4f}`, `ESS bulk min = {s['bhmm_diagnostics']['ess_bulk_min']:.1f}`, Divergences = `{s['bhmm_diagnostics']['divergences']}`.

### 4.3 Multivariate Bayesian Regime-Switching VAR(1)
`y_t = c_{{s_t}} + A_{{s_t}} y_{{t-1}} + ε_t,   ε_t ~ N(0, Σ_{{s_t}})` over `["ret_1d", "vol_21d", "pct_above_50dma", "fpi_z_60d", "dii_eq_5d", "inr_change_21d", "gilt_10y_change_21d"]`.
- **Diagnostics:** `R-hat max = {s['rsvar_diagnostics']['r_hat_max']:.4f}`, `ESS bulk min = {s['rsvar_diagnostics']['ess_bulk_min']:.1f}`, Divergences = `{s['rsvar_diagnostics']['divergences']}`.
- **Impulse Response Analysis:** Figure 4 shows how a 1-s.d. FII-outflow shock propagates differently under Risk-Off vs. Risk-On regimes.

### 4.4 Bayesian Deep Learning & Uncertainty Decomposition
Three architectures trained on strictly chronological splits (`2009–2016`):
1. **MC Dropout** (`p = 0.3`, 60 stochastic forward passes)
2. **Mean-Field Variational BNN** (reparameterized weights + analytical KL divergence)
3. **Deep Ensemble** (`M = 6` independent initialisations)

Predictive variance decomposes into **epistemic uncertainty** (`std_m[p_m(y | x)]`, reducible model disagreement) and **aleatoric uncertainty** (`(1/M) ∑_m H(p_m(y | x))`, irreducible market noise).

### 4.5 Dual Time-Series Foundation Models & Hybrid Bayesian Heads
1. **Amazon Chronos (`amazon/chronos-t5-tiny`):** Extracts pooled latent representations from 252-day rolling return windows, fed into an MC-Dropout Bayesian head.
   - Linear Probe Regime Accuracy: `{s['probe_chronos']['linear_probe_regime_acc']:.4f}` | Realized Vol R²: `{s['probe_chronos']['linear_probe_vol_r2']:.4f}`
2. **Patch-Transformer (TimesFM/Moirai-style):** 16-day scale-invariant patch encoder with multi-horizon quantile features + MC-Dropout head.
   - Linear Probe Regime Accuracy: `{s['probe_patch']['linear_probe_regime_acc']:.4f}` | Realized Vol R²: `{s['probe_patch']['linear_probe_vol_r2']:.4f}`

#### Sample-Efficiency Curve (Out-of-Sample RPS)
| Training Fraction | BDL From-Scratch RPS | Chronos Hybrid RPS |
| :---: | :---: | :---: |
{sample_eff_rows_md}

---

## Part 5: Ensembling, Proper Scoring & Conformal Calibration

### 5.1 Proper Scoring Rules & Model Comparison (2019–2024 OOS)
| Model | Ensemble Weight | Log Loss | Brier Score | RPS | Skill vs. Climatology | Skill vs. Persistence |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
{score_rows_md}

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
- **Online/Batch Reconciliation Gap (TV Distance):** `{bocpd['online_batch_recon_gap']:.5f}` (threshold ≤ 0.15)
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
- **Deflated Sharpe Ratio P(SR* > 0):** `{bt['deflated_sharpe_prob']:.3f}` | **Probability of Backtest Overfitting (PBO):** `{bt['pbo']:.3f}`
- **Average Annual Turnover:** `{bt['avg_annual_turnover']*100:.2f}%`

![Backtest NAV](figures/fig2_backtest_nav.png)

![RS-VAR IRF](figures/fig4_rsvar_irf.png)

### 6.3 Historical Indian Crisis Case Studies (Part C)
| Episode | Window | Nifty Return | Max Drawdown | Avg P(Risk-Off) | Max BOCPD CP | Dominant Regime |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
{crisis_rows_md}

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
{psi_rows_md}

- **Automated Retraining Trigger:** `needed = {s['retrain_trigger']['needed']}`, `reasons = {s['retrain_trigger']['reasons']}`

### 7.2 Cross-Language Validation (Python vs. R)
Implemented in `r_engine/regime_models.R` (`depmixS4`, `MSwM`, `changepoint`, `PerformanceAnalytics`) and reconciled via `r_engine/cross_validate_python_r.py`:

```json
{json.dumps(s['python_r_reconciliation'], indent=2)}
```

---

## Part 8: Self-Assessment & Audit Readiness Summary (Section A21)
1. **Log Loss vs. RPS:** Log loss penalizes any error on the true class identically regardless of ordinal distance, whereas RPS respects the ordered scale (`Risk-Off → Post-Shock → Transitional → Late-Cycle → Risk-On`). For ordered regimes, RPS is preferred.
2. **Accuracy Trap:** A constant `Risk-On` forecaster can achieve high accuracy in bull-dominated calendars while posting negative RPS skill vs. persistence because it misses every regime transition.
3. **Conformal & Murphy Decomposition:** Conformal prediction directly reduces **Reliability** error (miscalibration) while leaving **Resolution** (model discrimination) and **Uncertainty** (base-rate variance) untouched.
4. **Duration Assumption:** The 5-state HMM rejects the geometric duration null (`p < 0.05`), justifying sticky Dirichlet priors and HSMM duration modeling.
5. **Look-Ahead Control:** `enforce_pit()` shifts macro/flow/SIP releases by 1–5 trading days, and `align_to_nse_calendar()` prevents forward-filling returns.

---
*Strictly Private and Confidential · Zetheta Algorithms Private Limited · CIN: U62012MH2023PTC410415*
"""

    Path("reports/MAIN_REPORT.md").write_text(md, encoding="utf-8")

    body_html = markdown.markdown(md, extensions=["tables", "fenced_code"])
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Project 1A: Bayesian Regime Detection Engine (493561A)</title>
<style>
  @page {{
    size: A4;
    margin: 20mm 16mm 22mm 16mm;
    @bottom-center {{
      content: "Strictly Private and Confidential · Zetheta Algorithms Private Limited · CIN: U62012MH2023PTC410415";
      font-size: 8pt;
      color: #566573;
    }}
  }}
  body {{ font-family: 'Segoe UI', Calibri, Arial, sans-serif; max-width: 960px; margin: 28px auto; line-height: 1.55; color: #1b2631; font-size: 10.5pt; }}
  h1 {{ color: #0b3c5d; border-bottom: 2.5px solid #0b3c5d; padding-bottom: 6px; font-size: 20pt; }}
  h2 {{ color: #0b3c5d; border-bottom: 1.5px solid #d5dbdb; padding-bottom: 4px; margin-top: 28px; page-break-after: avoid; }}
  h3 {{ color: #1f618d; margin-top: 18px; page-break-after: avoid; }}
  table {{ border-collapse: collapse; width: 100%; margin: 14px 0; font-size: 9pt; page-break-inside: avoid; }}
  th, td {{ border: 1px solid #bdc3c7; padding: 6px 8px; text-align: left; }}
  th {{ background-color: #0b3c5d; color: #ffffff; font-weight: 600; }}
  tr:nth-child(even) td {{ background-color: #f8f9f9; }}
  img {{ max-width: 100%; height: auto; margin: 14px 0; border: 1px solid #d5dbdb; border-radius: 4px; page-break-inside: avoid; }}
  code {{ background: #f2f4f4; padding: 1px 4px; border-radius: 3px; font-family: Consolas, monospace; font-size: 9pt; }}
  pre {{ background: #f4f6f7; padding: 10px 12px; border-left: 3px solid #0b3c5d; overflow-x: auto; font-size: 8.5pt; page-break-inside: avoid; }}
  footer {{ margin-top: 36px; padding-top: 10px; border-top: 2px solid #0b3c5d; font-size: 8.5pt; color: #566573; text-align: center; }}
</style>
</head>
<body>
{body_html}
<footer>Strictly Private and Confidential · Zetheta Algorithms Private Limited · CIN: U62012MH2023PTC410415</footer>
</body>
</html>
"""
    Path("reports/MAIN_REPORT.html").write_text(html, encoding="utf-8")

    # Build editable Word (.docx) deliverable
    doc = docx.Document()
    sec = doc.sections[0]
    sec.footer.paragraphs[0].text = "Strictly Private and Confidential · Zetheta Algorithms Private Limited · CIN: U62012MH2023PTC410415"

    doc.add_heading("Project 1A: Bayesian Regime Detection Engine for Equity Direction Forecasting", level=0)
    doc.add_paragraph(
        "Role: Financial Data Analyst — Multi-Asset Solutions Desk, Kotak Mahindra AMC\n"
        "Program: ZeTheta WorkBridge Program (493561A) | CIN: U62012MH2023PTC410415"
    )

    doc.add_heading("1. Executive Summary & Empirical Highlights", level=1)
    doc.add_paragraph(
        f"Analyzed {dq['n_rows']} NSE trading sessions ({dq['start_date']} to {dq['end_date']}). "
        f"Walk-forward 2019–2024 overlay delivered Sharpe {bt['strategy_stats']['sharpe_ratio']:.3f} vs. "
        f"Nifty 50 Benchmark {bt['benchmark_stats']['sharpe_ratio']:.3f}, cutting Max Drawdown from "
        f"{bt['benchmark_stats']['max_drawdown']*100:.2f}% to {bt['strategy_stats']['max_drawdown']*100:.2f}%."
    )

    doc.add_heading("2. Model Comparison (2019–2024 Out-of-Sample Proper Scores)", level=1)
    _add_docx_table(
        doc,
        ["Model", "Weight", "Log Loss", "Brier", "RPS", "Skill vs Clim", "Skill vs Persist"],
        [[r["Model"], f"{r['Weight']:.4f}", f"{r['LogLoss']:.4f}", f"{r['Brier']:.4f}", f"{r['RPS']:.4f}", f"{r['Skill_vs_Clim']:+.4f}", f"{r['Skill_vs_Persist']:+.4f}"] for r in s["model_scores"]],
    )

    doc.add_heading("3. Walk-Forward Backtest (2019–2024)", level=1)
    _add_docx_table(
        doc,
        ["Metric", "Regime-Overlay Strategy", "Nifty 50 Benchmark"],
        [
            ["Total Return", f"{bt['strategy_stats']['total_return']*100:.2f}%", f"{bt['benchmark_stats']['total_return']*100:.2f}%"],
            ["CAGR", f"{bt['strategy_stats']['cagr']*100:.2f}%", f"{bt['benchmark_stats']['cagr']*100:.2f}%"],
            ["Annualized Vol", f"{bt['strategy_stats']['ann_vol']*100:.2f}%", f"{bt['benchmark_stats']['ann_vol']*100:.2f}%"],
            ["Sharpe Ratio", f"{bt['strategy_stats']['sharpe_ratio']:.3f}", f"{bt['benchmark_stats']['sharpe_ratio']:.3f}"],
            ["Max Drawdown", f"{bt['strategy_stats']['max_drawdown']*100:.2f}%", f"{bt['benchmark_stats']['max_drawdown']*100:.2f}%"],
        ],
    )

    doc.add_heading("4. Historical Indian Crisis Case Studies (Part C)", level=1)
    _add_docx_table(
        doc,
        ["Episode", "Window", "Nifty Return", "Max DD", "Avg P(Risk-Off)", "Max BOCPD", "Regime"],
        [[r["Episode"], f"{r['Start']}..{r['End']}", f"{r['Nifty_Return_Pct']:+.2f}%", f"{r['Max_Drawdown_Pct']:.2f}%", f"{r['Avg_P_RiskOff']:.4f}", f"{r['Max_BOCPD_CP_Prob']:.4f}", r["Dominant_Regime"]] for r in s["crisis_episodes"]],
    )

    doc.add_heading("5. Visual Diagnostics & Figures", level=1)
    for fig_name in ["fig1_regime_timeline.png", "fig2_backtest_nav.png", "fig3_reliability_diagram.png", "fig4_rsvar_irf.png"]:
        fig_path = Path("reports/figures") / fig_name
        if fig_path.exists():
            doc.add_picture(str(fig_path), width=Inches(6.2))

    doc.save("reports/493561A_Main_Report.docx")


if __name__ == "__main__":
    build_report()
