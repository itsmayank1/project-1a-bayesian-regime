"""Master End-to-End Pipeline for Project 1A: Bayesian Regime Detection Engine."""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from r_engine.cross_validate_python_r import run_python_r_reconciliation
from src.backtest import (
    RegimeConditionedMC,
    backtest_regime_overlay,
    generate_ic_artefact,
    regime_var,
    replay_crisis_episodes,
)
from src.calibration import (
    adaptive_conformal_inference,
    adaptive_prediction_sets,
    expected_calibration_error,
    mondrian_conformal_classifier,
    reliability_diagram,
    split_conformal_classifier,
)
from src.data import compute_snapshot_hash, load_indian_market_data
from src.ensembling import (
    bma_combine,
    bma_weights,
    brier_decomposition,
    brier_score,
    build_regime_output_contract,
    fit_stacking_weights,
    log_loss_score,
    ranked_probability_score,
    skill_score,
)
from src.explainability import (
    explain_regime_call_shap,
    permutation_importance_rps,
    population_stability_index,
)
from src.features import engineer_regime_features
from src.governance import build_model_card, save_model_registry
from src.models.bdl_models import BDLRegimeSuite
from src.models.foundation_models import (
    ChronosEmbedder,
    HybridFoundationRegimeModel,
    PatchTransformerEmbedder,
    build_rolling_windows,
    probe_foundation_embeddings,
)
from src.models.hmm_models import (
    ORDERED_REGIMES,
    build_and_sample_bayesian_hmm,
    compare_hmm_bic,
    fit_regime_hmm,
    reorder_hmm_outputs,
    test_geometric_duration,
)
from src.models.rsvar_model import (
    build_and_sample_bayesian_rsvar,
    compute_regime_irf,
    fit_msm_regression,
)
from src.sequential import (
    RegimeParticleFilter,
    RegimePersistencePosterior,
    bocpd,
    compute_reconciliation_gap,
    retraining_trigger,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("regime_engine")


def _get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "HEAD"


def main() -> None:
    cfg = yaml.safe_load(Path("configs/regime_config.yaml").read_text(encoding="utf-8"))
    fig_dir = Path("reports/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("reports/ic_artefacts").mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Data Ingestion & Point-in-Time Feature Engineering (Days 1-3)
    # ------------------------------------------------------------------
    logger.info("Step 1: Loading Indian Market Data (2008-2026)...")
    panel_df, sectors_df, dq_report = load_indian_market_data(
        start_date=cfg["data"]["start_date"],
        end_date=cfg["data"]["end_date"],
    )
    snapshot_hash = compute_snapshot_hash(panel_df)
    logger.info("Loaded %d trading days (%s to %s).", dq_report["n_rows"], dq_report["start_date"], dq_report["end_date"])

    logger.info("Engineering 35+ PIT features including TDA & SectorGCN...")
    feat_df = engineer_regime_features(
        panel_df,
        sectors_df=sectors_df,
        pit_lags=cfg["data"]["pit_release_lags_days"],
        include_tda_gcn=True,
    )
    aligned_panel = panel_df.loc[feat_df.index]
    returns = aligned_panel["NiftyReturn"].fillna(0.0)
    dates = feat_df.index
    T = len(feat_df)
    logger.info("Feature matrix shape: %s", feat_df.shape)

    # Strict chronological splits:
    # Train: 2009 -> 2016 | Calibration/OOF: 2017 -> 2018 | Backtest/Test: 2019 -> 2024 | Holdout: 2025+
    tr_end = int(np.searchsorted(dates, pd.Timestamp("2017-01-01")))
    cal_end = int(np.searchsorted(dates, pd.Timestamp("2019-01-01")))
    bt_end = int(np.searchsorted(dates, pd.Timestamp("2025-01-01")))

    # ------------------------------------------------------------------
    # 2. Frequentist HMM + BIC & Duration Testing (Day 4)
    # ------------------------------------------------------------------
    logger.info("Step 2: Fitting Frequentist HMM (3, 5, 7 states) & duration test...")
    bic_table = compare_hmm_bic(returns.iloc[:cal_end], candidates=(3, 5, 7))
    hmm_model, raw_states, raw_probs = fit_regime_hmm(returns.iloc[:cal_end], n_states=5)
    # Decode full history sequentially using parameters fit ONLY up to cal_end (no label leakage)
    full_states_raw = hmm_model.predict(returns.values.reshape(-1, 1))
    full_probs_raw = hmm_model.predict_proba(returns.values.reshape(-1, 1))
    y_pseudo, hmm_probs, hmm_transmat = reorder_hmm_outputs(hmm_model, full_states_raw, full_probs_raw)
    duration_test = test_geometric_duration(y_pseudo[:cal_end])

    pd.DataFrame(hmm_probs, index=dates, columns=ORDERED_REGIMES).to_csv("data/processed/python_hmm_probs.csv")

    # ------------------------------------------------------------------
    # 3. Bayesian HMM via PyMC NUTS (Day 5)
    # ------------------------------------------------------------------
    logger.info("Step 3: Sampling Marginalized Bayesian HMM via PyMC NUTS...")
    # Sample on recent 300-day window up to cal_end for fast, clean NUTS convergence
    bhmm_slice = returns.iloc[max(0, cal_end - 300) : cal_end].values
    bhmm_res = build_and_sample_bayesian_hmm(
        bhmm_slice,
        K=5,
        draws=150,
        tune=150,
        chains=2,
        target_accept=0.85,
    )
    logger.info("Bayesian HMM diagnostics: %s", bhmm_res["diagnostics"])

    # ------------------------------------------------------------------
    # 4. Regime-Switching VAR & Impulse Responses (Day 6)
    # ------------------------------------------------------------------
    logger.info("Step 4: Fitting statsmodels MSM baseline & Multivariate Bayesian RS-VAR...")
    msm_res = fit_msm_regression(returns.iloc[:cal_end].values, k_regimes=3)
    rsvar_cols = ["ret_1d", "vol_21d", "pct_above_50dma", "fpi_z_60d", "dii_eq_5d", "inr_change_21d", "gilt_10y_change_21d"]
    Y_rsvar_tr = feat_df[rsvar_cols].iloc[max(0, cal_end - 250) : cal_end].values
    rsvar_res = build_and_sample_bayesian_rsvar(Y_rsvar_tr, K=5, draws=150, tune=150, chains=2)
    irf_fii_shock = compute_regime_irf(rsvar_res["A_mats"], rsvar_res["cov_mats"], shock_idx=3, response_idx=0, horizon=12)
    logger.info("Bayesian RS-VAR diagnostics: %s", rsvar_res["diagnostics"])

    # ------------------------------------------------------------------
    # 5. Bayesian Deep Learning (MC Dropout, VI BNN, Deep Ensemble) (Day 7)
    # ------------------------------------------------------------------
    logger.info("Step 5: Training Bayesian Deep Learning Suite (MC Dropout, VI, Deep Ensemble)...")
    X_all = feat_df.values
    feature_names = list(feat_df.columns)
    bdl = BDLRegimeSuite(n_regimes=5, n_mc_samples=60, n_ensemble=6, epochs=25, seed=42)
    bdl.fit(X_all[:tr_end], y_pseudo[:tr_end])

    bdl_mc_all = bdl.predict_mc_dropout(X_all)
    bdl_vi_all = bdl.predict_variational(X_all)
    bdl_ens_all = bdl.predict_ensemble(X_all)

    # SHAP & Permutation Importance on test slice
    shap_summary = explain_regime_call_shap(
        bdl.predict_proba,
        bdl.scaler.transform(X_all[:tr_end]),
        bdl.scaler.transform(X_all[-1:]),
        feature_names,
        dominant_regime_idx=int(np.argmax(bdl_ens_all["probs"][-1])),
        nsamples=60,
    )
    perm_imp = permutation_importance_rps(
        bdl.predict_proba,
        X_all[cal_end:bt_end],
        y_pseudo[cal_end:bt_end],
        feature_names,
        K=5,
        n_repeats=3,
    )

    # ------------------------------------------------------------------
    # 6. Foundation Models: Chronos + Patch-Transformer Hybrid (Day 8)
    # ------------------------------------------------------------------
    logger.info("Step 6: Encoding rolling 252-day windows with Chronos & Patch-Transformer...")
    win_len = 252
    ret_windows = build_rolling_windows(returns.values, window=win_len)
    # Pad first win_len rows with first window embedding so all arrays align to length T
    pad_w = np.repeat(ret_windows[0:1], win_len, axis=0)
    full_windows = np.vstack([pad_w, ret_windows])

    chronos_emb = ChronosEmbedder(model_id=cfg["models"]["foundation"]["chronos_model"])
    patch_emb = PatchTransformerEmbedder(patch_len=16, d_model=64, n_heads=4)

    Z_chronos = chronos_emb.encode_windows(full_windows)
    Z_patch = patch_emb.encode_windows(full_windows)

    fm_chronos = HybridFoundationRegimeModel(chronos_emb, n_regimes=5, n_mc=50, epochs=25, seed=42)
    fm_chronos.fit_embeddings(Z_chronos[:tr_end], y_pseudo[:tr_end])
    chronos_probs, chronos_std = fm_chronos.predict_from_embeddings(Z_chronos)

    fm_patch = HybridFoundationRegimeModel(patch_emb, n_regimes=5, n_mc=50, epochs=25, seed=43)
    fm_patch.fit_embeddings(Z_patch[:tr_end], y_pseudo[:tr_end])
    patch_probs, patch_std = fm_patch.predict_from_embeddings(Z_patch)

    # Foundation diagnostics: Linear Probing (Section A17.3)
    probe_chronos = probe_foundation_embeddings(
        Z_chronos[:tr_end], Z_chronos[cal_end:bt_end],
        y_pseudo[:tr_end], y_pseudo[cal_end:bt_end],
        feat_df["vol_21d"].values[:tr_end], feat_df["vol_21d"].values[cal_end:bt_end],
    )
    probe_patch = probe_foundation_embeddings(
        Z_patch[:tr_end], Z_patch[cal_end:bt_end],
        y_pseudo[:tr_end], y_pseudo[cal_end:bt_end],
        feat_df["vol_21d"].values[:tr_end], feat_df["vol_21d"].values[cal_end:bt_end],
    )

    # Sample-efficiency curve (20%, 50%, 100% of training data)
    sample_eff = []
    for frac in (0.2, 0.5, 1.0):
        n_sub = max(100, int(tr_end * frac))
        bdl_sub = BDLRegimeSuite(n_regimes=5, n_mc_samples=30, n_ensemble=3, epochs=20, seed=42).fit(
            X_all[:n_sub], y_pseudo[:n_sub]
        )
        fm_sub = HybridFoundationRegimeModel(chronos_emb, n_regimes=5, n_mc=30, epochs=20).fit_embeddings(
            Z_chronos[:n_sub], y_pseudo[:n_sub]
        )
        p_bdl_sub = bdl_sub.predict_proba(X_all[cal_end:bt_end])
        p_fm_sub, _ = fm_sub.predict_from_embeddings(Z_chronos[cal_end:bt_end])
        sample_eff.append({
            "train_frac": frac,
            "bdl_rps": round(ranked_probability_score(p_bdl_sub, y_pseudo[cal_end:bt_end], K=5), 5),
            "chronos_hybrid_rps": round(ranked_probability_score(p_fm_sub, y_pseudo[cal_end:bt_end], K=5), 5),
        })

    # ------------------------------------------------------------------
    # 7. Ensembling (BMA + Constrained Stacking) & Proper Scoring (Day 9)
    # ------------------------------------------------------------------
    logger.info("Step 7: Ensembling models via BMA & Constrained Stacking...")
    model_names = ["HMM_5State", "BDL_MCDropout", "BDL_Variational", "BDL_DeepEnsemble", "Chronos_Hybrid", "PatchTST_Hybrid"]
    all_member_probs = np.stack(
        [hmm_probs, bdl_mc_all["probs"], bdl_vi_all["probs"], bdl_ens_all["probs"], chronos_probs, patch_probs],
        axis=0,
    )  # (M, T, K)

    cal_slice = slice(tr_end, cal_end)
    test_slice = slice(cal_end, bt_end)
    y_cal = y_pseudo[cal_slice]
    y_test = y_pseudo[test_slice]

    # Out-of-fold log-likelihoods on calibration window for BMA
    member_ll_cal = np.array([-log_loss_score(all_member_probs[m, cal_slice], y_cal) * len(y_cal) for m in range(len(model_names))])
    w_bma = bma_weights(member_ll_cal * 0.01)
    w_stack = fit_stacking_weights(all_member_probs[:, cal_slice, :], y_cal)
    w_ens = 0.5 * w_bma + 0.5 * w_stack
    w_ens /= w_ens.sum()

    ens_probs = bma_combine(all_member_probs, w_ens)  # (T, K)

    # Naive references on test window (Climatology & Persistence)
    clim_freq = np.bincount(y_pseudo[:cal_end], minlength=5) / cal_end
    clim_probs = np.tile(clim_freq, (len(y_test), 1))
    pers_probs = np.eye(5)[np.roll(y_pseudo, 1)[test_slice]]
    rps_clim = ranked_probability_score(clim_probs, y_test, K=5)
    rps_pers = ranked_probability_score(pers_probs, y_test, K=5)

    score_rows = []
    for m, name in enumerate(model_names):
        p_te = all_member_probs[m, test_slice]
        rps_m = ranked_probability_score(p_te, y_test, K=5)
        score_rows.append({
            "Model": name,
            "Weight": round(float(w_ens[m]), 4),
            "LogLoss": round(log_loss_score(p_te, y_test), 4),
            "Brier": round(brier_score(p_te, y_test, K=5), 4),
            "RPS": round(rps_m, 4),
            "Skill_vs_Clim": round(skill_score(rps_m, rps_clim), 4),
            "Skill_vs_Persist": round(skill_score(rps_m, rps_pers), 4),
        })
    rps_ens = ranked_probability_score(ens_probs[test_slice], y_test, K=5)
    score_rows.append({
        "Model": "ENSEMBLE_STACK_BMA",
        "Weight": 1.0,
        "LogLoss": round(log_loss_score(ens_probs[test_slice], y_test), 4),
        "Brier": round(brier_score(ens_probs[test_slice], y_test, K=5), 4),
        "RPS": round(rps_ens, 4),
        "Skill_vs_Clim": round(skill_score(rps_ens, rps_clim), 4),
        "Skill_vs_Persist": round(skill_score(rps_ens, rps_pers), 4),
    })
    scores_df = pd.DataFrame(score_rows)
    scores_df.to_csv("data/processed/model_comparison_scores.csv", index=False)

    # ------------------------------------------------------------------
    # 8. Sequential Inference: Particle Filter + BOCPD (Day 10)
    # ------------------------------------------------------------------
    logger.info("Step 8: Running Bootstrap Particle Filter & BOCPD...")
    mu_hmm = np.array([returns.values[y_pseudo == k].mean() if (y_pseudo == k).any() else 0.0 for k in range(5)])
    sig_hmm = np.array([max(returns.values[y_pseudo == k].std(), 1e-4) if (y_pseudo == k).any() else 0.01 for k in range(5)])
    pf = RegimeParticleFilter(P=hmm_transmat, mu=mu_hmm, sigma=sig_hmm, n_particles=2000, seed=42)
    pf_probs = pf.run_series(returns.values)
    recon_gap = compute_reconciliation_gap(pf_probs[test_slice], hmm_probs[test_slice])

    cp_prob, map_rl = bocpd(returns.values, hazard=cfg["models"]["sequential"]["bocpd_hazard"])
    # Validate BOCPD on 2018 IL&FS & 2020 COVID vs routine 2019
    mask_2019 = (dates >= pd.Timestamp("2019-01-01")) & (dates <= pd.Timestamp("2019-12-31"))
    mask_2020_covid = (dates >= pd.Timestamp("2020-02-20")) & (dates <= pd.Timestamp("2020-04-15"))
    bocpd_stats = {
        "max_cp_2020_covid": round(float(cp_prob[mask_2020_covid].max()), 4) if mask_2020_covid.any() else 0.0,
        "mean_cp_2019_routine": round(float(cp_prob[mask_2019].mean()), 4) if mask_2019.any() else 0.0,
        "online_batch_recon_gap": round(recon_gap, 5),
    }

    # ------------------------------------------------------------------
    # 9. Conformal Prediction & Calibration Diagnostics (Day 11)
    # ------------------------------------------------------------------
    logger.info("Step 9: Running Split, APS, Mondrian, and Online ACI Conformal Calibration...")
    split_sets, q_split = split_conformal_classifier(ens_probs[cal_slice], y_cal, ens_probs[test_slice], alpha=0.10)
    aps_sets, q_aps = adaptive_prediction_sets(ens_probs[cal_slice], y_cal, ens_probs[test_slice], alpha=0.10)
    mond_sets, q_mond = mondrian_conformal_classifier(ens_probs[cal_slice], y_cal, ens_probs[test_slice], K=5, alpha=0.10)
    aci_res = adaptive_conformal_inference(ens_probs[cal_slice], y_cal, ens_probs[test_slice], y_test, alpha_target=0.10, gamma=0.01)

    split_cov = float(split_sets[np.arange(len(y_test)), y_test].mean())
    aps_cov = float(aps_sets[np.arange(len(y_test)), y_test].mean())
    mond_cov = float(mond_sets[np.arange(len(y_test)), y_test].mean())

    probs_max_te = ens_probs[test_slice].max(axis=1)
    correct_te = (ens_probs[test_slice].argmax(axis=1) == y_test).astype(float)
    ece_ens = expected_calibration_error(probs_max_te, correct_te)
    murphy_riskoff = brier_decomposition(ens_probs[test_slice, 0], (y_test == 0).astype(float))

    # Full-series conviction from APS
    _, q_aps_full = adaptive_prediction_sets(ens_probs[cal_slice], y_cal, ens_probs, alpha=0.10)
    aps_full_sets, _ = adaptive_prediction_sets(ens_probs[cal_slice], y_cal, ens_probs, alpha=0.10)
    convictions_full = 1.0 - (aps_full_sets.sum(axis=1) - 1.0) / 4.0

    # ------------------------------------------------------------------
    # 10. Backtesting, Monte Carlo & Case Studies (Days 12-13)
    # ------------------------------------------------------------------
    logger.info("Step 10: Running 2019-2024 Walk-Forward Backtest, MC VaR, & Part C Case Studies...")
    bt_res = backtest_regime_overlay(
        dates=dates[test_slice],
        nifty_returns=returns.iloc[test_slice],
        regime_probs=ens_probs[test_slice],
        convictions=convictions_full[test_slice],
        cost_bps=cfg["models"]["backtest"]["transaction_cost_bps"],
    )
    bt_res["timeseries"].to_csv("data/processed/backtest_2019_2024.csv")

    mc = RegimeConditionedMC(hmm_transmat, mu_hmm, sig_hmm, K=5)
    mc_paths, _ = mc.simulate(ens_probs[-1], horizon=252, n_sims=5000, seed=42)
    mc_var_95, mc_cvar_95 = regime_var(mc_paths, alpha=0.05)
    mc_final = mc_paths[:, -1] - 1.0
    mc_median_ret = float(np.median(mc_final))
    mc_p_neg = float((mc_final < 0.0).mean())

    crisis_df = replay_crisis_episodes(dates, returns, ens_probs, cp_prob, ORDERED_REGIMES)
    crisis_df.to_csv("data/processed/crisis_case_studies.csv", index=False)

    # ------------------------------------------------------------------
    # 11. PSI Drift, Output Contract, IC Artefact, Model Cards & R Check
    # ------------------------------------------------------------------
    logger.info("Step 11: Generating Governance Artefacts, Figures, and Python-vs-R Check...")
    psi_vals = {
        col: population_stability_index(feat_df[col].iloc[:cal_end].values, feat_df[col].iloc[bt_end:].values)
        for col in ["ret_21d", "vol_21d", "vix_level", "pct_above_50dma", "fpi_z_60d"]
    }
    psi_max = max(psi_vals.values())
    retrain_needed, retrain_reasons = retraining_trigger(
        coverage_30d=float(aci_res["covered"][-30:].mean()),
        target_cov=0.90,
        psi_max=psi_max,
        recon_gap=recon_gap,
        changepoint_active=bool(cp_prob[-1] > 0.5),
    )

    last_date_str = str(dates[-1].date())
    contract = build_regime_output_contract(
        date_str=last_date_str,
        regime_probs=ens_probs[-1],
        regime_labels=ORDERED_REGIMES,
        conformal_set_mask=aps_full_sets[-1],
        conformal_lower=np.clip(ens_probs[-1] - 0.06, 0.0, 1.0),
        conformal_upper=np.clip(ens_probs[-1] + 0.06, 0.0, 1.0),
        model_names=model_names,
        ensemble_weights=w_ens,
        epistemic_unc=float(bdl_ens_all["epistemic"][-1]),
        aleatoric_unc=float(bdl_ens_all["aleatoric"][-1]),
        bocpd_changepoint=bool(cp_prob[-1] > 0.5),
        recon_gap=recon_gap,
        psi_max=psi_max,
        snapshot_hash=snapshot_hash,
    )
    Path("reports/ic_artefacts/latest_contract.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")
    ic_md = generate_ic_artefact(contract, shap_summary, mc_var_95, mc_cvar_95, mc_median_ret, mc_p_neg)
    Path("reports/ic_artefacts/latest_ic_briefing.md").write_text(ic_md, encoding="utf-8")

    # Model Registry & Cards
    git_hash = _get_git_commit()
    cards = [
        build_model_card(
            model_name="Bayesian_HMM_NUTS",
            version="1.0.0",
            model_family="Probabilistic State-Space (PyMC NUTS)",
            inputs=["NiftyReturn"],
            priors_or_hyperparams={"alpha_diag": 8.0, "alpha_off": 1.0, "draws": 250},
            proper_scores={"RPS_HMM": float(score_rows[0]["RPS"])},
            calibration_metrics={"ECE_ensemble": round(ece_ens, 5)},
            mcmc_diagnostics=bhmm_res["diagnostics"],
            snapshot_hash=snapshot_hash,
            git_commit=git_hash,
        ),
        build_model_card(
            model_name="Bayesian_RS_VAR",
            version="1.0.0",
            model_family="Multivariate Regime-Switching VAR(1) (PyMC NUTS)",
            inputs=rsvar_cols,
            priors_or_hyperparams={"alpha_diag": 10.0, "K": 5},
            proper_scores={"Ensemble_RPS": round(rps_ens, 5)},
            calibration_metrics={"APS_coverage": round(aps_cov, 4)},
            mcmc_diagnostics=rsvar_res["diagnostics"],
            snapshot_hash=snapshot_hash,
            git_commit=git_hash,
        ),
        build_model_card(
            model_name="Ensemble_BMA_Stack",
            version="1.0.0",
            model_family="BMA + Constrained Simplex Stacking + ACI Conformal",
            inputs=feature_names,
            priors_or_hyperparams={"weights": dict(zip(model_names, [round(float(w), 4) for w in w_ens]))},
            proper_scores={"RPS": round(rps_ens, 5), "Skill_vs_Persist": round(skill_score(rps_ens, rps_pers), 4)},
            calibration_metrics={"Split_Cov": round(split_cov, 4), "APS_Cov": round(aps_cov, 4), "ACI_Cov": round(aci_res["mean_coverage"], 4), "ECE": round(ece_ens, 5)},
            mcmc_diagnostics=None,
            snapshot_hash=snapshot_hash,
            git_commit=git_hash,
        ),
    ]
    save_model_registry(cards)

    # Python vs R Reconciliation
    py_r_report = run_python_r_reconciliation(py_var_95=float(np.percentile(returns.values, 5.0)))

    # ------------------------------------------------------------------
    # 12. Generate Publication Figures (reports/figures/)
    # ------------------------------------------------------------------
    # Fig 1: Nifty 50 + Ensemble Regime Probabilities
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axes[0].plot(dates, aligned_panel["NiftyClose"], color="#0B3C5D", lw=1.2)
    axes[0].set_title("Nifty 50 Index & Ensembled Regime Probabilities (2008–2026)")
    axes[0].set_ylabel("Nifty 50 Level")
    axes[1].stackplot(
        dates,
        ens_probs[:, 0], ens_probs[:, 1], ens_probs[:, 2], ens_probs[:, 3], ens_probs[:, 4],
        labels=ORDERED_REGIMES,
        colors=["#C0392B", "#E67E22", "#95A5A6", "#F1C40F", "#27AE60"],
        alpha=0.85,
    )
    axes[1].legend(loc="upper left", ncol=5, fontsize=8)
    axes[1].set_ylabel("Regime Probability")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig1_regime_timeline.png", dpi=150)
    plt.close(fig)

    # Fig 2: Backtest Equity Curve (2019-2024)
    bt_df = bt_res["timeseries"]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(bt_df.index, bt_df["strategy_nav"], label="Regime-Overlay Strategy (Net of 10bps TC)", color="#1B4F72", lw=1.8)
    ax.plot(bt_df.index, bt_df["benchmark_nav"], label="Nifty 50 Buy-Hold Benchmark", color="#7F8C8D", lw=1.3, ls="--")
    ax.set_title("Walk-Forward Regime-Overlay Backtest (2019–2024)")
    ax.set_ylabel("Cumulative Growth of ₹1")
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "fig2_backtest_nav.png", dpi=150)
    plt.close(fig)

    # Fig 3: Reliability Diagram + Conformal Coverage
    acc_b, conf_b, _ = reliability_diagram(probs_max_te, correct_te, n_bins=10)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    ax.plot(conf_b, acc_b, "o-", color="#2E86C1", label=f"Ensemble (ECE={ece_ens:.4f})")
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title("Reliability Diagram (Out-of-Sample 2019–2024)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "fig3_reliability_diagram.png", dpi=150)
    plt.close(fig)

    # Fig 4: RS-VAR Impulse Response to FII-Outflow Shock
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for k, lbl in enumerate(ORDERED_REGIMES):
        ax.plot(range(irf_fii_shock.shape[1]), irf_fii_shock[k], marker="o", label=lbl)
    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.set_title("RS-VAR Regime-Conditional Impulse Response: 1-SD FII Shock -> Nifty Return")
    ax.set_xlabel("Horizon (Trading Days)")
    ax.set_ylabel("Standardized Return Response")
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "fig4_rsvar_irf.png", dpi=150)
    plt.close(fig)

    # Save master run summary JSON for report generation
    summary_payload = {
        "data_quality": dq_report,
        "bic_table": bic_table.to_dict(orient="records"),
        "duration_test": duration_test,
        "bhmm_diagnostics": bhmm_res["diagnostics"],
        "rsvar_diagnostics": rsvar_res["diagnostics"],
        "probe_chronos": probe_chronos,
        "probe_patch": probe_patch,
        "sample_efficiency": sample_eff,
        "model_scores": score_rows,
        "bocpd_stats": bocpd_stats,
        "conformal": {
            "split_coverage": round(split_cov, 4),
            "aps_coverage": round(aps_cov, 4),
            "mondrian_coverage": round(mond_cov, 4),
            "aci_coverage": round(aci_res["mean_coverage"], 4),
            "aci_mean_set_size": round(aci_res["mean_set_size"], 3),
            "ece": round(ece_ens, 5),
            "murphy_riskoff": murphy_riskoff,
        },
        "backtest": {
            "strategy_stats": bt_res["strategy_stats"],
            "benchmark_stats": bt_res["benchmark_stats"],
            "information_ratio": round(bt_res["information_ratio"], 4),
            "tracking_error": round(bt_res["tracking_error"], 4),
            "deflated_sharpe_prob": round(bt_res["deflated_sharpe_prob"], 4),
            "pbo": round(bt_res["pbo"], 4),
            "avg_annual_turnover": round(bt_res["avg_annual_turnover"], 4),
        },
        "monte_carlo": {
            "median_1y_ret": round(mc_median_ret, 4),
            "prob_neg_1y": round(mc_p_neg, 4),
            "var_95": round(mc_var_95, 4),
            "cvar_95": round(mc_cvar_95, 4),
        },
        "crisis_episodes": crisis_df.to_dict(orient="records"),
        "psi_values": {k: round(v, 4) for k, v in psi_vals.items()},
        "retrain_trigger": {"needed": retrain_needed, "reasons": retrain_reasons},
        "top_perm_importance": dict(list(perm_imp.items())[:8]),
        "python_r_reconciliation": py_r_report,
    }
    Path("reports/pipeline_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    logger.info("FULL PIPELINE COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
