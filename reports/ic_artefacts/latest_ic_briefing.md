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
