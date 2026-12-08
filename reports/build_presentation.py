"""Generate the 18-slide PowerPoint (.pptx) Deliverable 6 with real tables and embedded figures."""

from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

NAVY = RGBColor(11, 60, 93)
GOLD = RGBColor(230, 126, 34)
DARK = RGBColor(27, 38, 49)
MUTED = RGBColor(86, 101, 115)
WHITE = RGBColor(255, 255, 255)
FOOTER_TEXT = "Strictly Private & Confidential · Zetheta Algorithms Private Limited · CIN: U62012MH2023PTC410415"


def _add_footer(slide, prs: Presentation, slide_num: int) -> None:
    tb = slide.shapes.add_textbox(Inches(0.5), prs.slide_height - Inches(0.4), prs.slide_width - Inches(1.0), Inches(0.3))
    tf = tb.text_frame
    p = tf.paragraphs[0]
    p.text = f"{FOOTER_TEXT}    |    Slide {slide_num}/18"
    p.font.size = Pt(9)
    p.font.color.rgb = MUTED


def _add_header(slide, prs: Presentation, title: str) -> None:
    bar = slide.shapes.add_shape(1, Inches(0), Inches(0), prs.slide_width, Inches(0.9))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.18), prs.slide_width - Inches(1.0), Inches(0.6))
    p = tb.text_frame.paragraphs[0]
    p.text = title
    p.font.size = Pt(22)
    p.font.bold = True
    p.font.color.rgb = WHITE


def _add_bullets(slide, bullets: list[str], top: float = 1.15, left: float = 0.6, width: float = 12.1, font_size: int = 15) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(5.5))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, text in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"•  {text}"
        p.font.size = Pt(font_size)
        p.font.color.rgb = DARK
        p.space_after = Pt(10)


def _add_table(slide, headers: list[str], rows: list[list[str]], top: float = 1.3, left: float = 0.5, width: float = 12.3, height: float = 4.5, font_size: int = 11) -> None:
    table_shape = slide.shapes.add_table(1 + len(rows), len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = table_shape.table
    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.bold = True
        p.font.size = Pt(font_size)
        p.font.color.rgb = WHITE
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = tbl.cell(i + 1, j)
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.size = Pt(font_size)
            p.font.color.rgb = DARK


def build_pptx(summary_path: str | Path = "reports/pipeline_summary.json") -> None:
    s = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    dq = s["data_quality"]
    bt = s["backtest"]
    conf = s["conformal"]
    mc = s["monte_carlo"]
    bocpd = s["bocpd_stats"]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Slide 1: Title
    s1 = prs.slides.add_slide(blank)
    bg = s1.shapes.add_shape(1, Inches(0), Inches(0), prs.slide_width, prs.slide_height)
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()
    tb = s1.shapes.add_textbox(Inches(0.9), Inches(1.8), Inches(11.5), Inches(3.5))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = "Project 1A (493561A): Bayesian Regime Detection Engine\nfor Equity Direction Forecasting"
    p0.font.size = Pt(34)
    p0.font.bold = True
    p0.font.color.rgb = WHITE
    p1 = tf.add_paragraph()
    p1.text = "\nFinancial Data Analyst — Kotak Mahindra Asset Management Company Limited\nMayank Upadhayay | ZeTheta WorkBridge Program"
    p1.font.size = Pt(18)
    p1.font.color.rgb = GOLD
    p2 = tf.add_paragraph()
    p2.text = "\nDirection over price. Calibrated probability over point forecast. Documented ensemble over black box."
    p2.font.size = Pt(15)
    p2.font.color.rgb = WHITE

    # Slide 2: Indian MF Context
    s2 = prs.slides.add_slide(blank)
    _add_header(s2, prs, "Indian Mutual Fund Ecosystem & Regulatory Mandate")
    _add_bullets(s2, [
        "Indian MF AUM crossed ₹70 lakh crore (2025); monthly SIP inflows exceed ₹26,000 crore.",
        "Domestic Institutional Investors (DIIs) have displaced FPIs as the dominant marginal buyer.",
        "SPIVA India scorecards highlight active large-cap alpha compression; TER caps require rigorous process.",
        "SEBI Categorisation (2017) restricts universes: tilts must remain within permitted scheme sleeves.",
        "Risk-O-Meter (2021) & Mid/Small-Cap Stress Tests (2024) require explainable, regime-conditioned risk.",
    ])
    _add_footer(s2, prs, 2)

    # Slide 3: Why Price Prediction Fails
    s3 = prs.slides.add_slide(blank)
    _add_header(s3, prs, "The Directional Thesis: Why Price Prediction Fails")
    _add_bullets(s3, [
        "Signal-to-Noise Collapse: 1-year equity variance is dominated by unpredictable macro shocks.",
        "Non-Stationarity: Feature-return relationships invert across regimes (2017–20 growth vs. 2018–19 mid-cap drawdown vs. 2020 COVID).",
        "Honest-Uncertainty Problem: Point forecasts ('Nifty +12%') are untestable in real time and erode IC trust.",
        "Solution: Discriminate between 5 ordered latent regimes with calibrated conformal uncertainty.",
    ])
    _add_footer(s3, prs, 3)

    # Slide 4: 5-State Regime Taxonomy (Table)
    s4 = prs.slides.add_slide(blank)
    _add_header(s4, prs, "Five-State Ordered Indian Equity Regime Taxonomy")
    _add_table(s4, ["Index", "Regime", "Market Signature", "Typical Indian Indicators"], [
        ["0", "Risk-Off", "Acute drawdown, deleveraging", "Nifty < 200-DMA, India VIX > 22, FPI outflows, INR depreciation"],
        ["1", "Post-Shock", "Volatility decay, base-building", "VIX decaying, oversold breadth recovering, spreads compressing"],
        ["2", "Transitional", "Boundary state, conflicting signals", "Mixed breadth, VIX 14–22, elevated epistemic uncertainty"],
        ["3", "Late-Cycle", "Mature expansion, narrow leadership", "Nifty > 200-DMA, narrow breadth, mid/small-cap divergence"],
        ["4", "Risk-On", "Broad rally, earnings expansion", "Nifty 50-DMA > 200-DMA, VIX < 14, breadth > 70%"],
    ], height=4.2)
    _add_footer(s4, prs, 4)

    # Slide 5: PIT Data & 45 Features
    s5 = prs.slides.add_slide(blank)
    _add_header(s5, prs, f"Point-in-Time Data ({dq['n_rows']} Days) & 45 Engineered Features")
    _add_bullets(s5, [
        f"Universe: {dq['n_rows']} NSE trading sessions ({dq['start_date']} to {dq['end_date']}), SHA-256: {dq['snapshot_sha256'][:16]}...",
        "NSE Calendar Alignment: Global series forward-filled <= 3 sessions; zero ffill on returns or flows.",
        "PIT Availability Lags: Macro (+1d), FII/DII flows (+1d), AMFI SIP totals (+5d).",
        "45 Features: Returns/Trend/Vol, India VIX, Breadth, Cap-Split (Mid/Small vs Large), Macro/FX, Flows, TDA (ripser H0/H1), SectorGCN.",
    ])
    _add_footer(s5, prs, 5)

    # Slide 6: HMM & Bayesian HMM
    s6 = prs.slides.add_slide(blank)
    _add_header(s6, prs, "Frequentist HMM & Marginalized Bayesian HMM (PyMC NUTS)")
    _add_table(s6, ["K States", "Log-Likelihood", "Parameters", "AIC", "BIC"], [
        [str(r["n_states"]), f"{r['log_likelihood']:.2f}", str(r["n_params"]), f"{r['AIC']:.2f}", f"{r['BIC']:.2f}"]
        for r in s["bic_table"]
    ], top=1.2, height=2.2)
    _add_bullets(s6, [
        f"Geometric Duration Test: {s['duration_test']['n_episodes']} episodes, KS={s['duration_test']['ks_stat']:.4f}, p={s['duration_test']['p_value']:.2e} -> Reject geometric null.",
        f"PyMC NUTS Marginalized Forward Algorithm: R-hat max = {s['bhmm_diagnostics']['r_hat_max']:.4f}, Divergences = {s['bhmm_diagnostics']['divergences']}.",
    ], top=3.8, font_size=14)
    _add_footer(s6, prs, 6)

    # Slide 7: RS-VAR + IRF Figure
    s7 = prs.slides.add_slide(blank)
    _add_header(s7, prs, "Multivariate Bayesian RS-VAR(1) & FII-Shock Impulse Response")
    _add_bullets(s7, [
        "Jointly models Nifty return, vol, breadth, FII z-score, DII flow, USDINR, and 10Y Gilt.",
        "Recovers regime-conditional covariances and Cholesky Impulse Response Functions (IRF).",
    ], top=1.1, font_size=14)
    if Path("reports/figures/fig4_rsvar_irf.png").exists():
        s7.shapes.add_picture("reports/figures/fig4_rsvar_irf.png", Inches(2.2), Inches(2.3), width=Inches(8.8))
    _add_footer(s7, prs, 7)

    # Slide 8: BDL & SHAP
    s8 = prs.slides.add_slide(blank)
    _add_header(s8, prs, "Bayesian Deep Learning, Uncertainty Split & SHAP")
    _add_bullets(s8, [
        "Three BDL Architectures: MC Dropout (p=0.3), Mean-Field Variational BNN, Deep Ensemble (M=6).",
        "Decomposes total uncertainty into Epistemic (model disagreement) and Aleatoric (irreducible noise).",
        "Top RPS Permutation Drivers: " + ", ".join(list(s["top_perm_importance"].keys())[:5]),
        "KernelSHAP provides per-day plain-language feature attributions for Investment Committee audit.",
    ])
    _add_footer(s8, prs, 8)

    # Slide 9: Dual Foundation Models
    s9 = prs.slides.add_slide(blank)
    _add_header(s9, prs, "Dual Time-Series Foundation Models & Sample Efficiency")
    _add_bullets(s9, [
        f"Chronos (amazon/chronos-t5-tiny) + Bayesian Head: Linear Probe Acc = {s['probe_chronos']['linear_probe_regime_acc']:.4f}",
        f"Patch-Transformer (TimesFM-style) + Bayesian Head: Linear Probe Acc = {s['probe_patch']['linear_probe_regime_acc']:.4f}",
    ], top=1.1, font_size=14)
    _add_table(s9, ["Training Data Fraction", "BDL From-Scratch RPS", "Chronos Hybrid RPS"], [
        [f"{int(r['train_frac']*100)}%", f"{r['bdl_rps']:.5f}", f"{r['chronos_hybrid_rps']:.5f}"]
        for r in s["sample_efficiency"]
    ], top=2.6, height=2.5)
    _add_footer(s9, prs, 9)

    # Slide 10: Model Comparison Table
    s10 = prs.slides.add_slide(blank)
    _add_header(s10, prs, "Ensembling & Proper Scoring Rules (2019–2024 OOS)")
    _add_table(s10, ["Model", "Weight", "Log Loss", "Brier", "RPS", "Skill vs Clim", "Skill vs Persist"], [
        [r["Model"], f"{r['Weight']:.4f}", f"{r['LogLoss']:.4f}", f"{r['Brier']:.4f}", f"{r['RPS']:.4f}", f"{r['Skill_vs_Clim']:+.4f}", f"{r['Skill_vs_Persist']:+.4f}"]
        for r in s["model_scores"]
    ], top=1.2, height=4.8, font_size=11)
    _add_footer(s10, prs, 10)

    # Slide 11: Conformal & Reliability Figure
    s11 = prs.slides.add_slide(blank)
    _add_header(s11, prs, "Conformal Prediction (90% Target) & Empirical Calibration")
    _add_bullets(s11, [
        f"Split Coverage: {conf['split_coverage']:.2%} | APS: {conf['aps_coverage']:.2%} | Mondrian: {conf['mondrian_coverage']:.2%}",
        f"Online ACI Coverage: {conf['aci_coverage']:.2%} (mean set size = {conf['aci_mean_set_size']:.2f}) | ECE = {conf['ece']:.5f}",
    ], top=1.1, width=6.2, font_size=14)
    if Path("reports/figures/fig3_reliability_diagram.png").exists():
        s11.shapes.add_picture("reports/figures/fig3_reliability_diagram.png", Inches(6.8), Inches(1.2), width=Inches(5.8))
    _add_footer(s11, prs, 11)

    # Slide 12: Sequential Inference
    s12 = prs.slides.add_slide(blank)
    _add_header(s12, prs, "Two-Speed Sequential Inference: Particle Filter + BOCPD")
    _add_bullets(s12, [
        "Nightly Batch (~02:00 IST): Refits Bayesian HMM/RS-VAR, updates stacking weights & conformal quantiles.",
        "Intraday / EOD Online Loop: 2,000-particle Bootstrap Filter + Normal-Gamma BOCPD.",
        f"Online/Batch Reconciliation Gap (TV): {bocpd['online_batch_recon_gap']:.5f}",
        f"BOCPD Changepoint Validation: 2020 COVID Peak = {bocpd['max_cp_2020_covid']:.4f} vs 2019 Routine = {bocpd['mean_cp_2019_routine']:.4f}",
    ])
    _add_footer(s12, prs, 12)

    # Slide 13: Regime Timeline Figure
    s13 = prs.slides.add_slide(blank)
    _add_header(s13, prs, "Ensembled Indian Equity Regime Timeline (2008–2026)")
    if Path("reports/figures/fig1_regime_timeline.png").exists():
        s13.shapes.add_picture("reports/figures/fig1_regime_timeline.png", Inches(0.8), Inches(1.1), width=Inches(11.6))
    _add_footer(s13, prs, 13)

    # Slide 14: Backtest Results Table + NAV Figure
    s14 = prs.slides.add_slide(blank)
    _add_header(s14, prs, "Walk-Forward Regime-Overlay Backtest (2019–2024, Net 10 bps TC)")
    _add_table(s14, ["Metric", "Overlay Strategy", "Nifty 50"], [
        ["CAGR", f"{bt['strategy_stats']['cagr']*100:.2f}%", f"{bt['benchmark_stats']['cagr']*100:.2f}%"],
        ["Annualized Vol", f"{bt['strategy_stats']['ann_vol']*100:.2f}%", f"{bt['benchmark_stats']['ann_vol']*100:.2f}%"],
        ["Sharpe Ratio", f"{bt['strategy_stats']['sharpe_ratio']:.3f}", f"{bt['benchmark_stats']['sharpe_ratio']:.3f}"],
        ["Max Drawdown", f"{bt['strategy_stats']['max_drawdown']*100:.2f}%", f"{bt['benchmark_stats']['max_drawdown']*100:.2f}%"],
    ], top=1.2, left=0.5, width=5.6, height=3.2, font_size=11)
    _add_bullets(s14, [
        f"IR: {bt['information_ratio']:.3f} | TE: {bt['tracking_error']*100:.2f}%",
        f"DSR Prob: {bt['deflated_sharpe_prob']:.3f} | PBO: {bt['pbo']:.3f}",
    ], top=4.7, left=0.5, width=5.6, font_size=13)
    if Path("reports/figures/fig2_backtest_nav.png").exists():
        s14.shapes.add_picture("reports/figures/fig2_backtest_nav.png", Inches(6.3), Inches(1.3), width=Inches(6.6))
    _add_footer(s14, prs, 14)

    # Slide 15: Part C Crisis Case Studies
    s15 = prs.slides.add_slide(blank)
    _add_header(s15, prs, "Historical Indian Crisis Replay (Part C Case Studies)")
    _add_table(s15, ["Episode", "Window", "Nifty Ret", "Max DD", "Avg P(Risk-Off)", "Max BOCPD", "Dominant"], [
        [r["Episode"], f"{r['Start']}..{r['End']}", f"{r['Nifty_Return_Pct']:+.2f}%", f"{r['Max_Drawdown_Pct']:.2f}%", f"{r['Avg_P_RiskOff']:.4f}", f"{r['Max_BOCPD_CP_Prob']:.4f}", r["Dominant_Regime"]]
        for r in s["crisis_episodes"]
    ], top=1.3, height=4.4, font_size=11)
    _add_footer(s15, prs, 15)

    # Slide 16: Monte Carlo & IC Artefact
    s16 = prs.slides.add_slide(blank)
    _add_header(s16, prs, "Regime-Conditioned Monte Carlo & Investment Committee Artefact")
    _add_bullets(s16, [
        f"1-Year Conditional Median Return: {mc['median_1y_ret']*100:+.2f}%",
        f"Probability of Negative 1Y Return: {mc['prob_neg_1y']*100:.2f}%",
        f"95% Value-at-Risk (VaR): {mc['var_95']*100:+.2f}% | 95% CVaR: {mc['cvar_95']*100:+.2f}%",
        "Daily JSON Output Contract records probabilities, 90% conformal set, SHAP rationale, and SHA-256 lineage.",
    ])
    _add_footer(s16, prs, 16)

    # Slide 17: Gamification & R Cross-Check
    s17 = prs.slides.add_slide(blank)
    _add_header(s17, prs, "Regime Lab Gamification & Python–R Cross-Validation")
    _add_bullets(s17, [
        "Regime Lab: 9-Level Campaign (Indicator Novice -> Regulator's Choice), Stress Test & Coach Modes.",
        "1,000-Point Rubric: Accuracy (200), Calibration (200), Bayesian Rigour (200), Ensembling (150), Allocation (100), Audit (100), Reporting (50).",
        "R Codebase (r_engine/regime_models.R): depmixS4, MSwM, changepoint, PerformanceAnalytics + Python reconciliation.",
    ])
    _add_footer(s17, prs, 17)

    # Slide 18: Governance & Handover
    s18 = prs.slides.add_slide(blank)
    _add_header(s18, prs, "Governance, SEBI Readiness & Repository Handover")
    _add_bullets(s18, [
        "Immutable Model Registry (reports/model_cards/model_registry.json) with full priors, diagnostics & commit hash.",
        "Automated Retraining Triggers: 30d coverage shortfall, PSI > 0.25, recon gap > 0.15, BOCPD changepoint.",
        "All 7 unit/integration tests passing (pytest -v); Private GitHub repo ready for @ZethetaIntern transfer.",
    ])
    _add_footer(s18, prs, 18)

    prs.save("reports/493561A_Presentation_18_Slides.pptx")


if __name__ == "__main__":
    build_pptx()
