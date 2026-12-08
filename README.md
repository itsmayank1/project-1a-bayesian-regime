# Project 1A: Bayesian Regime Detection Engine for Equity Direction Forecasting

**Role:** Financial Data Analyst — Multi-Asset Solutions Desk, Kotak Mahindra Asset Management Company Limited  
**Program:** ZeTheta WorkBridge Program (`493561A`)  
**Confidentiality:** Strictly Private and Confidential · Zetheta Algorithms Private Limited · CIN: `U62012MH2023PTC410415`

---

## Overview
This repository implements a production-grade, regulator-compatible **Bayesian Regime Detection Engine** for long-only Indian equity mutual fund schemes. It classifies the Indian equity market into five ordered latent states (`Risk-Off`, `Post-Shock`, `Transitional`, `Late-Cycle`, `Risk-On`) with calibrated conformal uncertainty, combining:
- **Frequentist & Marginalized Bayesian HMMs** (`hmmlearn` + `PyMC` NUTS with sticky Dirichlet priors & geometric-duration null tests)
- **Multivariate Bayesian Regime-Switching VAR(1)** (`statsmodels` baseline + `PyMC` NUTS with regime-conditional covariance & Cholesky Impulse Response Functions)
- **Bayesian Deep Learning** (MC Dropout, Mean-Field Variational BNN, Deep Ensemble with epistemic/aleatoric decomposition & KernelSHAP)
- **Dual Time-Series Foundation Models** (Amazon `Chronos` + `PatchTransformer` hybrid Bayesian heads, linear probing, and sample-efficiency curves)
- **Ensembling & Proper Scoring** (Bayesian Model Averaging + Constrained Simplex Stacking, Log Loss, Brier + Murphy Decomposition, Ranked Probability Score, Skill vs. Climatology/Persistence)
- **Sequential & Online Inference** (Bootstrap Particle Filter + Normal-Gamma BOCPD + Online/Batch reconciliation & PSI drift triggers)
- **Conformal Prediction** (Split, Adaptive Prediction Sets [APS], Mondrian, and Online Adaptive Conformal Inference [ACI])
- **Walk-Forward Backtester & Regime-Conditioned Monte Carlo** (2019–2024 overlay with hysteresis, no-trade band, Deflated Sharpe Ratio, PBO, 5 Indian crisis case studies, and Investment Committee artefact generator)
- **Cross-Language R Engine** (`depmixS4`, `MSwM`, `changepoint`, `PerformanceAnalytics`)

---

## Repository Structure
```
├── configs/
│   └── regime_config.yaml           # Master hyperparameters, tickers, PIT lags, backtest rules
├── src/
│   ├── data/                        # NSE calendar alignment, PIT lag enforcement, Yahoo Finance + macro/flow loader
│   ├── features/                    # 35+ features: returns, VIX, breadth, cap-split, flows, TDA (ripser), SectorGCN
│   ├── models/                      # HMM, Bayesian HMM (PyMC), RS-VAR (PyMC), BDL Suite, Chronos + PatchTST
│   ├── ensembling/                  # BMA, constrained stacking, RPS/Brier/LogLoss, Output Contract
│   ├── sequential/                  # Particle Filter, BOCPD, Beta-Bernoulli & Dirichlet conjugate updaters
│   ├── calibration/                 # Split, APS, Mondrian, Online ACI, CQR, ECE & reliability diagrams
│   ├── explainability/              # KernelSHAP, RPS permutation importance, PSI drift monitoring
│   ├── backtest/                    # 2019–2024 overlay, Regime-Conditioned MC VaR/CVaR, DSR, PBO, IC artefacts
│   └── governance/                  # Model Cards & immutable Model Registry
├── r_engine/
│   ├── regime_models.R              # R implementation (depmixS4, MSwM, changepoint, PerformanceAnalytics)
│   └── cross_validate_python_r.py   # Python vs R numerical reconciliation
├── reports/
│   ├── MAIN_REPORT.md / .html       # Comprehensive technical report
│   ├── presentation_18_slides.md    # 18-slide executive presentation
│   ├── demo_video_script.md         # 10-minute live regime call demo script
│   ├── figures/                     # Generated regime, backtest, calibration & IRF plots
│   ├── ic_artefacts/                # Daily JSON Output Contract & IC Briefing Markdown
│   └── model_cards/                 # Model registry & Python-vs-R reconciliation JSON
├── tests/
│   └── test_regime_engine.py        # Unit & integration test suite
└── run_pipeline.py                  # Master end-to-end execution script
```

---

## Quickstart
```bash
# Run unit & integration tests
python -m pytest -v

# Run full end-to-end pipeline on Indian market data (2008–2026)
python run_pipeline.py

# Build updated Main Report (Markdown + print-ready HTML)
python reports/build_main_report.py
```
