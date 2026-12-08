"""Unit and integration tests for Project 1A: Bayesian Regime Detection Engine."""

import numpy as np
import pandas as pd

from src.backtest import (
    RegimeConditionedMC,
    apply_no_trade_band,
    conviction_scaled_tilt,
    deflated_sharpe_ratio,
    purged_kfold_indices,
    regime_var,
)
from src.calibration import (
    adaptive_conformal_inference,
    adaptive_prediction_sets,
    expected_calibration_error,
    split_conformal_classifier,
)
from src.data import align_to_nse_calendar, enforce_pit
from src.ensembling import (
    bma_combine,
    bma_weights,
    brier_decomposition,
    fit_stacking_weights,
    ranked_probability_score,
    skill_score,
)
from src.models.hmm_models import fit_regime_hmm, reorder_hmm_outputs, test_geometric_duration
from src.sequential import RegimeParticleFilter, RegimePersistencePosterior, bocpd, retraining_trigger


def test_pit_lag_prevents_lookahead():
    dates = pd.date_range("2024-01-01", periods=10, freq="B")
    df = pd.DataFrame({"macro": np.arange(10, dtype=float), "price": np.arange(10, dtype=float)}, index=dates)
    lagged = enforce_pit(df, {"macro": 2})
    assert np.isnan(lagged["macro"].iloc[0])
    assert np.isnan(lagged["macro"].iloc[1])
    assert lagged["macro"].iloc[2] == 0.0
    assert lagged["price"].iloc[0] == 0.0


def test_nse_calendar_alignment_no_ffill_on_returns():
    nse = pd.date_range("2024-01-01", periods=5, freq="B")
    s_ret = pd.Series([0.01, np.nan, 0.02], index=[nse[0], nse[1], nse[4]])
    s_fx = pd.Series([83.0, 83.2], index=[nse[0], nse[3]])
    aligned = align_to_nse_calendar({"nifty_return": s_ret, "usdinr": s_fx}, nse)
    assert np.isnan(aligned["nifty_return"].iloc[1])
    assert aligned["usdinr"].iloc[1] == 83.0


def test_hmm_ordering_and_duration_test():
    rng = np.random.default_rng(42)
    rets = np.concatenate([rng.normal(-0.02, 0.03, 80), rng.normal(0.002, 0.008, 120), rng.normal(0.0, 0.015, 100)])
    model, states, probs = fit_regime_hmm(rets, n_states=5, seed=42)
    ord_states, ord_probs, ord_P = reorder_hmm_outputs(model, states, probs)
    assert ord_probs.shape == (300, 5)
    assert np.allclose(ord_probs.sum(axis=1), 1.0, atol=1e-5)
    assert np.allclose(ord_P.sum(axis=1), 1.0, atol=1e-5)
    dur = test_geometric_duration(ord_states)
    assert dur["n_episodes"] >= 1


def test_proper_scoring_and_stacking():
    rng = np.random.default_rng(7)
    y = rng.integers(0, 5, size=200)
    p1 = np.full((200, 5), 0.2)
    p2 = np.eye(5)[y] * 0.7 + 0.06
    p2 /= p2.sum(axis=1, keepdims=True)
    rps1 = ranked_probability_score(p1, y, K=5)
    rps2 = ranked_probability_score(p2, y, K=5)
    assert rps2 < rps1
    assert skill_score(rps2, rps1) > 0.0

    w = fit_stacking_weights(np.stack([p1, p2], axis=0), y)
    assert np.isclose(w.sum(), 1.0)
    assert w[1] > w[0]

    w_bma = bma_weights(np.array([-200.0, -100.0]))
    comb = bma_combine(np.stack([p1, p2], axis=0), w_bma)
    assert comb.shape == (200, 5)

    decomp = brier_decomposition(p2[:, 0], (y == 0).astype(float))
    assert np.isclose(decomp["brier"], decomp["reliability"] - decomp["resolution"] + decomp["uncertainty"])


def test_sequential_particle_filter_and_bocpd():
    post = RegimePersistencePosterior(alpha=2.0, beta=1.0)
    post.update(persisted=55, transitioned=5)
    assert 0.85 < post.posterior_mean() < 0.95

    P = np.eye(5) * 0.8 + 0.05
    P /= P.sum(axis=1, keepdims=True)
    pf = RegimeParticleFilter(P=P, mu=np.linspace(-0.01, 0.01, 5), sigma=np.full(5, 0.01), n_particles=500)
    out = pf.run_series(np.random.default_rng(1).normal(0, 0.01, 30))
    assert out.shape == (30, 5)
    assert np.allclose(out.sum(axis=1), 1.0, atol=1e-5)

    data = np.concatenate([np.random.default_rng(2).normal(0, 0.005, 60), np.random.default_rng(3).normal(-0.03, 0.03, 40)])
    cp, rl = bocpd(data, hazard=0.02)
    assert cp.shape == (100,)
    assert cp[60:70].max() > cp[10:50].mean()

    trig, reasons = retraining_trigger(0.80, 0.90, 0.30, 0.20, True)
    assert trig and len(reasons) == 4


def test_conformal_prediction_and_ece():
    rng = np.random.default_rng(11)
    y_cal = rng.integers(0, 5, size=200)
    y_test = rng.integers(0, 5, size=100)
    cal_p = np.eye(5)[y_cal] * 0.6 + 0.08
    cal_p /= cal_p.sum(axis=1, keepdims=True)
    te_p = np.eye(5)[y_test] * 0.6 + 0.08
    te_p /= te_p.sum(axis=1, keepdims=True)

    sets_s, _ = split_conformal_classifier(cal_p, y_cal, te_p, alpha=0.10)
    sets_a, _ = adaptive_prediction_sets(cal_p, y_cal, te_p, alpha=0.10)
    aci = adaptive_conformal_inference(cal_p, y_cal, te_p, y_test, alpha_target=0.10)
    assert sets_s[np.arange(100), y_test].mean() >= 0.85
    assert sets_a[np.arange(100), y_test].mean() >= 0.85
    assert aci["mean_coverage"] >= 0.80
    ece = expected_calibration_error(te_p.max(axis=1), (te_p.argmax(axis=1) == y_test).astype(float))
    assert 0.0 <= ece <= 1.0


def test_backtest_mc_and_purged_cv():
    splits = purged_kfold_indices(200, n_splits=4, label_horizon=10, embargo=5)
    assert len(splits) == 4
    for tr, te in splits:
        assert len(np.intersect1d(tr, te)) == 0

    P = np.eye(5) * 0.9 + 0.025
    P /= P.sum(axis=1, keepdims=True)
    mc = RegimeConditionedMC(P, np.linspace(-0.002, 0.001, 5), np.full(5, 0.01), K=5)
    paths, _ = mc.simulate(np.array([0.1, 0.1, 0.2, 0.2, 0.4]), horizon=60, n_sims=500)
    var95, cvar95 = regime_var(paths, alpha=0.05)
    assert cvar95 <= var95

    assert abs(conviction_scaled_tilt(0.05, 0.04, 0.8) - 0.10) <= 0.10
    w_adj = apply_no_trade_band(np.array([0.905]), np.array([0.90]), band=0.015)
    assert w_adj[0] == 0.90
    assert 0.0 <= deflated_sharpe_ratio(0.08, 1000, 10) <= 1.0
