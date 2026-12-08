# Project 1A: 10-Minute Demonstration Video Script
**Title:** Live Regime Call Walkthrough — Raw Indian Market Data to Investment Committee Artefact  
**Presenter:** Mayank Upadhayay | **Role:** Financial Data Analyst (Kotak Mahindra AMC)

---

### [0:00 – 1:30] Introduction & The Directional Thesis
- Introduce the problem: Why 30 years of point-forecasting Nifty levels fails at mutual fund horizons (signal-to-noise, non-stationarity, honest uncertainty).
- State the core mantra: *"Direction over price. Calibrated probability over point forecast. A documented ensemble over a single black box."*
- Show the 5-state Indian equity regime taxonomy (`Risk-Off`, `Post-Shock`, `Transitional`, `Late-Cycle`, `Risk-On`).

### [1:30 – 3:30] Point-in-Time Data & Feature Pipeline
- Walk through `src/data/indian_market_loader.py` and `src/features/regime_features.py`.
- Highlight NSE calendar alignment, PIT availability lags (`enforce_pit`), SHA-256 data snapshot hashing, TDA persistent homology (`ripser`), and `SectorGCN` embeddings.

### [3:30 – 5:30] Multi-Model Bayesian & Foundation Stack
- Show `src/models/hmm_models.py` (BIC comparison, geometric duration test, marginalized PyMC NUTS Bayesian HMM with $\hat{R} < 1.01$).
- Show `src/models/rsvar_model.py` (multivariate RS-VAR impulse response to 1-s.d. FII outflow shock).
- Show `src/models/bdl_models.py` (epistemic vs. aleatoric split) & `src/models/foundation_models.py` (Chronos + Patch-Transformer hybrid).

### [5:30 – 7:30] Ensembling, Conformal Calibration & Online Inference
- Show `src/ensembling/ensemble.py` (BMA + constrained stacking, Ranked Probability Score skill vs. persistence).
- Show `src/calibration/conformal.py` (APS & Online ACI maintaining 90% coverage under shift, reliability diagram & ECE).
- Show `src/sequential/online_engine.py` (Particle Filter + BOCPD firing on 2020 COVID & 2018 IL&FS).

### [7:30 – 9:30] Live Regime Call -> Backtest -> IC Artefact
- Run `run_pipeline.py` live and open `reports/ic_artefacts/latest_contract.json` and `reports/ic_artefacts/latest_ic_briefing.md`.
- Walk through today's regime probabilities, 90% conformal prediction set, SHAP top drivers, 2019–2024 Information Ratio / Deflated Sharpe / PBO, and 1Y Regime-Conditioned Monte Carlo VaR/CVaR.

### [9:30 – 10:00] Governance, R Cross-Check & Conclusion
- Briefly show `r_engine/regime_models.R`, `reports/model_cards/model_registry.json`, and confirm private GitHub repo readiness for `@ZethetaIntern` transfer.
