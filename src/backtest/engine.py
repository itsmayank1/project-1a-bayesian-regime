"""Backtesting Engine, Regime-Conditioned Monte Carlo, Black-Litterman Overlay & IC Artefacts (Sections A13, A16, A22, Part C)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew


def purged_kfold_indices(
    n: int,
    n_splits: int = 5,
    label_horizon: int = 21,
    embargo: int = 10,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_idx, test_idx) with purging and embargo for time series (Section A22.1)."""
    fold_sizes = np.full(n_splits, n // n_splits)
    fold_sizes[: n % n_splits] += 1
    bounds, start = [], 0
    for fs in fold_sizes:
        bounds.append((start, start + int(fs)))
        start += int(fs)
    all_idx = np.arange(n)
    splits = []
    for t0, t1 in bounds:
        test_idx = all_idx[t0:t1]
        purge_lo = max(0, t0 - label_horizon)
        purge_hi = min(n, t1 + label_horizon + embargo)
        train_mask = np.ones(n, dtype=bool)
        train_mask[purge_lo:purge_hi] = False
        splits.append((all_idx[train_mask], test_idx))
    return splits


def mixture_moments(
    regime_probs: np.ndarray,
    regime_means: np.ndarray,
    regime_covs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Probability-weighted mixture mean and covariance including regime dispersion (Section A16.1)."""
    w = regime_probs / np.maximum(regime_probs.sum(), 1e-12)
    mu = np.tensordot(w, regime_means, axes=(0, 0))
    within = np.tensordot(w, regime_covs, axes=(0, 0))
    diff = regime_means - mu
    between = np.einsum("k,ki,kj->ij", w, diff, diff)
    return mu, within + between


def black_litterman_regime(
    w_mkt: np.ndarray,
    Sigma: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    Omega: np.ndarray,
    tau: float = 0.05,
    delta: float = 2.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Black-Litterman posterior expected returns & weights from regime views (Section A16.2)."""
    pi = delta * Sigma @ w_mkt
    tS = tau * Sigma + 1e-8 * np.eye(len(w_mkt))
    Omega_reg = Omega + 1e-8 * np.eye(len(Q))
    A_ = np.linalg.inv(tS) + P.T @ np.linalg.inv(Omega_reg) @ P
    b_ = np.linalg.inv(tS) @ pi + P.T @ np.linalg.inv(Omega_reg) @ Q
    mu_bl = np.linalg.solve(A_, b_)
    w_opt = np.linalg.solve(delta * Sigma + 1e-8 * np.eye(len(w_mkt)), mu_bl)
    return mu_bl, w_opt


def conviction_scaled_tilt(
    edge: float,
    variance: float,
    conviction: float,
    kelly_fraction: float = 0.5,
    max_tilt: float = 0.10,
) -> float:
    """Fractional-Kelly tilt scaled by calibrated conformal conviction (Section A16.3)."""
    raw = kelly_fraction * (edge / max(variance, 1e-9))
    tilt = raw * float(np.clip(conviction, 0.0, 1.0))
    return float(np.clip(tilt, -max_tilt, max_tilt))


def apply_no_trade_band(target_w: np.ndarray, current_w: np.ndarray, band: float = 0.015) -> np.ndarray:
    """Suppress tiny rebalances to control turnover (Section A16.4)."""
    delta = target_w - current_w
    delta[np.abs(delta) < band] = 0.0
    return current_w + delta


class RegimeConditionedMC:
    """Monte Carlo path simulator conditioned on regime transition matrix and posterior probs (Section A13.1)."""

    def __init__(
        self,
        transition_matrix: np.ndarray,
        regime_returns: np.ndarray,
        regime_vols: np.ndarray,
        K: int = 5,
    ) -> None:
        self.P = np.asarray(transition_matrix, dtype=float)
        self.mu = np.asarray(regime_returns, dtype=float)
        self.sig = np.asarray(regime_vols, dtype=float)
        self.K = K

    def simulate(
        self,
        init_regime_dist: np.ndarray,
        horizon: int = 252,
        n_sims: int = 5000,
        seed: int = 42,
    ) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        p0 = np.asarray(init_regime_dist, dtype=float)
        p0 = p0 / p0.sum()
        s0 = rng.choice(self.K, size=n_sims, p=p0)
        states = np.zeros((n_sims, horizon), dtype=int)
        states[:, 0] = s0
        for t in range(1, horizon):
            probs = self.P[states[:, t - 1]]
            cum = probs.cumsum(axis=1)
            u = rng.random(n_sims)
            states[:, t] = (u[:, None] < cum).argmax(axis=1)
        mu_t = self.mu[states]
        sig_t = self.sig[states]
        eps = rng.standard_normal((n_sims, horizon))
        rets = np.clip(mu_t + sig_t * eps, -0.5, 0.5)
        paths = np.exp(np.cumsum(np.log1p(rets), axis=1))
        return paths, states

    def percentile_paths(
        self,
        paths: np.ndarray,
        qs: tuple[float, ...] = (0.05, 0.25, 0.50, 0.75, 0.95),
    ) -> dict[float, np.ndarray]:
        return {q: np.percentile(paths, q * 100.0, axis=0) for q in qs}


def regime_var(paths: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    """Compute Value-at-Risk and Conditional VaR (CVaR) on final MC wealth distribution (Section A13.2)."""
    final = paths[:, -1] - 1.0
    var = float(np.percentile(final, alpha * 100.0))
    tail = final[final <= var]
    cvar = float(tail.mean()) if len(tail) > 0 else var
    return var, cvar


def deflated_sharpe_ratio(
    sharpe_daily: float,
    n_obs: int,
    n_trials: int,
    skew_val: float = 0.0,
    kurt_val: float = 3.0,
) -> float:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014): P(true SR > 0) after selection (Section A22.3)."""
    e_max = np.sqrt(2.0 * np.log(n_trials)) if n_trials > 1 else 0.0
    sr_std = np.sqrt(max((1.0 - skew_val * sharpe_daily + (kurt_val - 1.0) / 4.0 * sharpe_daily**2) / max(n_obs - 1, 1), 1e-12))
    z = (sharpe_daily - e_max * sr_std) / max(sr_std, 1e-12)
    return float(norm.cdf(z))


def compute_pbo(trial_returns_matrix: np.ndarray, n_blocks: int = 8) -> float:
    """Probability of Backtest Overfitting (PBO) via CSCV (Section A22.4).

    Args:
        trial_returns_matrix: (T, N_trials) daily excess returns across N_trials configurations.
    """
    from itertools import combinations

    T, n_trials = trial_returns_matrix.shape
    block_size = T // n_blocks
    if block_size < 10 or n_trials < 2:
        return 0.5
    blocks = [trial_returns_matrix[i * block_size : (i + 1) * block_size] for i in range(n_blocks)]
    half = n_blocks // 2
    underperform = 0
    total = 0
    for is_idx in combinations(range(n_blocks), half):
        oos_idx = [j for j in range(n_blocks) if j not in is_idx]
        is_ret = np.vstack([blocks[i] for i in is_idx])
        oos_ret = np.vstack([blocks[j] for j in oos_idx])

        is_sr = is_ret.mean(axis=0) / np.maximum(is_ret.std(axis=0), 1e-9)
        oos_sr = oos_ret.mean(axis=0) / np.maximum(oos_ret.std(axis=0), 1e-9)
        best_is = int(np.argmax(is_sr))
        if oos_sr[best_is] < np.median(oos_sr):
            underperform += 1
        total += 1
    return float(underperform / max(total, 1))


def backtest_regime_overlay(
    dates: pd.DatetimeIndex,
    nifty_returns: pd.Series,
    regime_probs: np.ndarray,
    convictions: np.ndarray,
    days_to_event: np.ndarray | None = None,
    enter_thresh: float = 0.60,
    exit_thresh: float = 0.40,
    no_trade_band: float = 0.015,
    cost_bps: float = 10.0,
    n_trials_tested: int = 12,
) -> dict[str, Any]:
    """Backtest long-only Indian mutual fund equity/cash overlay with hysteresis & transaction costs (Section A16.4 & D3)."""
    rets = np.asarray(nifty_returns, dtype=float)
    T = len(rets)
    # Ordered regimes: 0=Risk-Off, 1=Post-Shock, 2=Transitional, 3=Late-Cycle, 4=Risk-On
    p_stress = regime_probs[:, 0]  # Risk-Off
    p_late = regime_probs[:, 3]    # Late-Cycle
    p_bull = regime_probs[:, 4] + 0.5 * regime_probs[:, 1]  # Risk-On + Post-Shock

    eq_weights = np.ones(T, dtype=float)
    cur_w = 0.90  # Default long-only equity scheme weight (10% cash buffer)
    in_defensive = False
    turnover_arr = np.zeros(T, dtype=float)

    for t in range(T):
        conv = float(convictions[t])
        if days_to_event is not None and 0 <= days_to_event[t] < 5:
            conv *= 0.5  # Calendar-aware damping (Section C5.3)

        # Hysteresis state machine
        if not in_defensive and (p_stress[t] + 0.5 * p_late[t]) >= enter_thresh:
            in_defensive = True
        elif in_defensive and p_bull[t] >= enter_thresh:
            in_defensive = False
        elif in_defensive and (p_stress[t] + 0.5 * p_late[t]) < exit_thresh:
            in_defensive = False

        if in_defensive:
            tilt = -conviction_scaled_tilt(edge=0.08, variance=0.04, conviction=conv, kelly_fraction=0.5, max_tilt=0.25)
        else:
            tilt = conviction_scaled_tilt(edge=0.04 * (p_bull[t] - 0.5), variance=0.04, conviction=conv, kelly_fraction=0.5, max_tilt=0.08)

        target_w = float(np.clip(0.90 + tilt, 0.65, 0.98))
        new_w_arr = apply_no_trade_band(np.array([target_w]), np.array([cur_w]), band=no_trade_band)
        new_w = float(new_w_arr[0])
        turnover_arr[t] = abs(new_w - cur_w)
        cur_w = new_w
        eq_weights[t] = cur_w

    # Lag weights by 1 day (trade at close, earn next-day return)
    w_lag = np.roll(eq_weights, 1)
    w_lag[0] = 0.90
    cash_ret_daily = 0.065 / 252.0  # ~6.5% TREPS / T-bill yield
    tc = turnover_arr * (cost_bps / 10000.0)
    strat_rets = w_lag * rets + (1.0 - w_lag) * cash_ret_daily - tc
    bench_rets = rets
    excess_rets = strat_rets - bench_rets

    def _perf(r: np.ndarray) -> dict[str, float]:
        cum = np.cumprod(1.0 + r)
        peak = np.maximum.accumulate(cum)
        dd = cum / peak - 1.0
        ann_ret = float((cum[-1] ** (252.0 / max(len(r), 1))) - 1.0)
        ann_vol = float(np.std(r) * np.sqrt(252.0))
        sr = float(np.mean(r) / max(np.std(r), 1e-12) * np.sqrt(252.0))
        return {
            "total_return": float(cum[-1] - 1.0),
            "cagr": ann_ret,
            "ann_vol": ann_vol,
            "sharpe_ratio": sr,
            "max_drawdown": float(dd.min()),
        }

    strat_stats = _perf(strat_rets)
    bench_stats = _perf(bench_rets)
    te = float(np.std(excess_rets) * np.sqrt(252.0))
    ir = float(np.mean(excess_rets) * 252.0 / max(te, 1e-12))
    sr_daily = float(np.mean(strat_rets) / max(np.std(strat_rets), 1e-12))
    dsr = deflated_sharpe_ratio(
        sr_daily,
        n_obs=T,
        n_trials=n_trials_tested,
        skew_val=float(skew(strat_rets)),
        kurt_val=float(kurtosis(strat_rets, fisher=False)),
    )

    # Generate synthetic trial grid for PBO evaluation across threshold/band variants
    trial_grid = []
    for th in (0.50, 0.55, 0.60, 0.65):
        for bd in (0.01, 0.015, 0.025):
            w_tmp = np.where(p_stress >= th, 0.70, 0.92)
            r_tmp = np.roll(w_tmp, 1) * rets + (1.0 - np.roll(w_tmp, 1)) * cash_ret_daily - bench_rets
            trial_grid.append(r_tmp)
    pbo = compute_pbo(np.column_stack(trial_grid))

    bt_df = pd.DataFrame(
        {
            "equity_weight": eq_weights,
            "strategy_ret": strat_rets,
            "benchmark_ret": bench_rets,
            "excess_ret": excess_rets,
            "strategy_nav": np.cumprod(1.0 + strat_rets),
            "benchmark_nav": np.cumprod(1.0 + bench_rets),
        },
        index=dates,
    )

    return {
        "timeseries": bt_df,
        "strategy_stats": strat_stats,
        "benchmark_stats": bench_stats,
        "information_ratio": ir,
        "tracking_error": te,
        "deflated_sharpe_prob": dsr,
        "pbo": pbo,
        "avg_annual_turnover": float(turnover_arr.sum() / max(T / 252.0, 1.0)),
    }


def replay_crisis_episodes(
    dates: pd.DatetimeIndex,
    nifty_returns: pd.Series,
    regime_probs: np.ndarray,
    cp_prob: np.ndarray,
    regime_labels: list[str],
) -> pd.DataFrame:
    """Replay the 5 historical Indian market crisis case studies (Part C)."""
    episodes = [
        ("2013 Taper Tantrum", "2013-05-01", "2013-09-30"),
        ("2017-18 Mid-Cap Correction", "2017-11-01", "2018-10-31"),
        ("2018 IL&FS Credit Shock", "2018-08-15", "2018-11-15"),
        ("2020 COVID Crash", "2020-02-15", "2020-05-31"),
        ("2024 Election Verdict", "2024-05-20", "2024-06-15"),
    ]
    rows = []
    for name, s_dt, e_dt in episodes:
        mask = (dates >= pd.Timestamp(s_dt)) & (dates <= pd.Timestamp(e_dt))
        if mask.sum() == 0:
            continue
        sub_r = nifty_returns.iloc[mask].values
        sub_p = regime_probs[mask]
        sub_cp = cp_prob[mask]
        cum_ret = float(np.prod(1.0 + sub_r) - 1.0)
        cum = np.cumprod(1.0 + sub_r)
        max_dd = float((cum / np.maximum.accumulate(cum) - 1.0).min())
        avg_probs = sub_p.mean(axis=0)
        dom = regime_labels[int(np.argmax(avg_probs))]
        rows.append(
            {
                "Episode": name,
                "Start": s_dt,
                "End": e_dt,
                "Nifty_Return_Pct": round(cum_ret * 100.0, 2),
                "Max_Drawdown_Pct": round(max_dd * 100.0, 2),
                "Avg_P_RiskOff": round(float(avg_probs[0]), 4),
                "Avg_P_LateCycle": round(float(avg_probs[3]), 4),
                "Max_BOCPD_CP_Prob": round(float(sub_cp.max()), 4),
                "Dominant_Regime": dom,
            }
        )
    return pd.DataFrame(rows)


def generate_ic_artefact(
    contract: dict[str, Any],
    shap_summary: dict[str, Any],
    mc_var_95: float,
    mc_cvar_95: float,
    mc_median_ret: float,
    mc_p_neg: float,
) -> str:
    """Generate regulator-grade Investment Committee briefing artefact (Sections A13.3 & D3)."""
    pos_str = ", ".join(f"{k} ({v:+.4f})" for k, v in shap_summary.get("top_positive", [])[:3])
    neg_str = ", ".join(f"{k} ({v:+.4f})" for k, v in shap_summary.get("top_negative", [])[:3])

    return f"""# Investment Committee Regime Briefing Artefact
**Date:** {contract['Date']} | **DateKey:** {contract['DateKey']}
**Scheme Universe:** Long-Only Indian Equity Mutual Fund Line-Up (Kotak Mahindra AMC Solutions)

## 1. Combined Regime Output Contract
- **Dominant Regime:** `{contract['DominantRegime']}`
- **90% Conformal Prediction Set:** `{contract['ConformalSet_90pct']}`
- **Conviction Score:** `{contract['Conviction']:.3f}` (1 - normalized conformal width)
- **Posterior Probabilities:** {contract['Probabilities']}
- **Uncertainty Split:** Epistemic = `{contract['EpistemicUnc']:.5f}` | Aleatoric = `{contract['AleatoricUnc']:.5f}`
- **Dominant Ensemble Member:** `{contract['DominantModel']}` (weight = `{contract['DominantModelWeight']:.3f}`)

## 2. Model Health & Audit Lineage
- **BOCPD Changepoint Active:** `{contract['HealthFlags']['bocpd_changepoint']}`
- **Online / Batch Reconciliation Gap:** `{contract['HealthFlags']['online_batch_recon_gap']:.5f}`
- **Max Feature PSI:** `{contract['HealthFlags']['psi_max']:.5f}`
- **Data Snapshot SHA-256:** `{contract['Lineage']['data_snapshot_sha256']}`
- **Model Version:** `{contract['Lineage']['source']}`

## 3. SHAP Plain-Language Rationale
- **Top Positive Drivers:** {pos_str}
- **Top Offsetting Drivers:** {neg_str}

## 4. Regime-Conditioned Monte Carlo Outlook (1-Year Horizon)
- Conditional on current regime probabilities, **median 1Y expected return:** `{mc_median_ret * 100:+.1f}%`
- **Probability of negative 1Y return:** `{mc_p_neg * 100:.1f}%`
- **Worst-case (5th percentile VaR) 1Y return:** `{mc_var_95 * 100:+.1f}%`
- **Expected Shortfall (CVaR 95%):** `{mc_cvar_95 * 100:+.1f}%`

---
*Strictly Private & Confidential · Zetheta Algorithms Private Limited · CIN: U62012MH2023PTC410415*
"""
