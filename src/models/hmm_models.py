"""Frequentist HMM, Duration Testing (HSMM check), and Marginalized Bayesian HMM (PyMC NUTS)."""

from __future__ import annotations

from typing import Any

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor
import pytensor.tensor as pt
from hmmlearn import hmm
from scipy import stats

# Ordered from most stressed (0) to most bullish (4) for Ranked Probability Score (Section A14.2)
ORDERED_REGIMES: list[str] = ["Risk-Off", "Post-Shock", "Transitional", "Late-Cycle", "Risk-On"]


def sticky_transition_prior(K: int = 5, alpha: float = 1.0, kappa: float = 12.0) -> np.ndarray:
    """Asymmetric Dirichlet concentration matrix approximating Sticky HDP-HMM (Section A15.2)."""
    return alpha * np.ones((K, K)) + kappa * np.eye(K)


def fit_regime_hmm(
    returns: pd.Series | np.ndarray,
    n_states: int = 5,
    n_iter: int = 300,
    seed: int = 42,
) -> tuple[hmm.GaussianHMM, np.ndarray, np.ndarray]:
    """Fit a Gaussian-emission HMM to a return series (Section A3.2)."""
    arr = np.asarray(returns, dtype=float).reshape(-1, 1)
    model = hmm.GaussianHMM(
        n_components=n_states,
        covariance_type="diag",
        n_iter=n_iter,
        random_state=seed,
        tol=1e-5,
    )
    model.fit(arr)
    states = model.predict(arr)
    state_probs = model.predict_proba(arr)
    return model, states, state_probs


def label_regimes(model: hmm.GaussianHMM, K: int = 5) -> dict[int, int]:
    """Map raw HMM state indices to ordered economic regime indices 0..K-1 (Risk-Off=0 .. Risk-On=4).

    Orders states by (mean_return, -volatility) ascending so that Risk-Off (lowest mean, highest vol)
    receives index 0 and Risk-On (highest mean, lowest vol) receives index K-1.
    """
    summary = []
    for i in range(K):
        mu = float(model.means_[i, 0])
        sig = float(np.sqrt(model.covars_[i, 0, 0]))
        summary.append((i, mu, sig))
    summary.sort(key=lambda x: (x[1], -x[2]))  # ascending: Risk-Off first, Risk-On last
    return {summary[r][0]: r for r in range(K)}


def reorder_hmm_outputs(
    model: hmm.GaussianHMM,
    states: np.ndarray,
    probs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reorder decoded states, probability columns, and transition matrix to match ORDERED_REGIMES."""
    K = model.n_components
    mapping = label_regimes(model, K=K)
    inv_map = {v: k for k, v in mapping.items()}
    order = [inv_map[r] for r in range(K)]
    ordered_states = np.array([mapping[s] for s in states], dtype=int)
    ordered_probs = probs[:, order]
    ordered_transmat = model.transmat_[np.ix_(order, order)]
    return ordered_states, ordered_probs, ordered_transmat


def compare_hmm_bic(
    returns: pd.Series | np.ndarray,
    candidates: tuple[int, ...] = (3, 5, 7),
    seed: int = 42,
) -> pd.DataFrame:
    """Compare 3-, 5-, and 7-state Gaussian HMMs by log-likelihood, AIC, and BIC (Day 4)."""
    arr = np.asarray(returns, dtype=float).reshape(-1, 1)
    T = len(arr)
    rows = []
    for k in candidates:
        model, _, _ = fit_regime_hmm(arr, n_states=k, seed=seed)
        ll = float(model.score(arr))
        n_params = k * (k - 1) + 2 * k + (k - 1)
        aic = 2 * n_params - 2 * ll
        bic = n_params * np.log(T) - 2 * ll
        rows.append(
            {
                "n_states": k,
                "log_likelihood": ll,
                "n_params": n_params,
                "AIC": aic,
                "BIC": bic,
            }
        )
    return pd.DataFrame(rows)


def test_geometric_duration(states: np.ndarray) -> dict[str, Any]:
    """Extract run-length durations and test against a geometric null (Section A15.3)."""
    durations: list[int] = []
    if len(states) == 0:
        return {"mean_duration": 0.0, "ks_stat": 0.0, "p_value": 1.0, "reject_geometric_null": False}

    cur = states[0]
    run = 1
    for s in states[1:]:
        if s == cur:
            run += 1
        else:
            durations.append(run)
            cur = s
            run = 1
    durations.append(run)

    dur_arr = np.asarray(durations, dtype=float)
    mean_dur = float(dur_arr.mean())
    p_hat = 1.0 / max(mean_dur, 1.001)
    # Compare empirical CDF against geometric(p_hat) via one-sample KS test
    ks_stat, p_val = stats.kstest(dur_arr, "geom", args=(p_hat,))
    return {
        "n_episodes": len(durations),
        "mean_duration_days": mean_dur,
        "median_duration_days": float(np.median(dur_arr)),
        "max_duration_days": int(dur_arr.max()),
        "implied_exit_prob": p_hat,
        "ks_stat": float(ks_stat),
        "p_value": float(p_val),
        "reject_geometric_null": bool(p_val < 0.05),
    }


test_geometric_duration.__test__ = False


def _forward_loglik_pytensor(
    obs: pt.TensorVariable,
    mu: pt.TensorVariable,
    sigma: pt.TensorVariable,
    log_P: pt.TensorVariable,
    log_pi: pt.TensorVariable,
) -> pt.TensorVariable:
    """Marginalize discrete HMM states using log-space forward algorithm in PyTensor."""
    # log_emit: (T, K)
    log_emit = -0.5 * pt.log(2.0 * np.pi * sigma**2) - 0.5 * ((obs[:, None] - mu[None, :]) / sigma[None, :]) ** 2
    alpha_0 = log_pi + log_emit[0]

    def step(log_emit_t, alpha_prev, log_P_mat):
        # alpha_prev: (K,), log_P_mat: (K, K)
        # log_sum_exp over previous state i: logsumexp(alpha_prev[:, None] + log_P_mat, axis=0)
        trans = pm.math.logsumexp(alpha_prev[:, None] + log_P_mat, axis=0)
        return trans + log_emit_t

    alphas, _ = pytensor.scan(
        fn=step,
        sequences=[log_emit[1:]],
        outputs_info=[alpha_0],
        non_sequences=[log_P],
    )
    return pm.math.logsumexp(alphas[-1])


def _forward_backward_probs_np(
    obs: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    P: np.ndarray,
    pi: np.ndarray,
) -> np.ndarray:
    """Compute exact smoothed posterior regime probabilities P(s_t | y_{1:T}, theta) in NumPy."""
    T = len(obs)
    K = len(mu)
    log_P = np.log(np.clip(P, 1e-12, 1.0))
    log_pi = np.log(np.clip(pi, 1e-12, 1.0))
    log_emit = -0.5 * np.log(2.0 * np.pi * sigma**2) - 0.5 * ((obs[:, None] - mu[None, :]) / sigma[None, :]) ** 2

    log_alpha = np.zeros((T, K))
    log_alpha[0] = log_pi + log_emit[0]
    for t in range(1, T):
        m = log_alpha[t - 1, :, None] + log_P
        mx = m.max(axis=0)
        log_alpha[t] = mx + np.log(np.exp(m - mx).sum(axis=0)) + log_emit[t]

    log_beta = np.zeros((T, K))
    for t in range(T - 2, -1, -1):
        m = log_P + log_emit[t + 1, None, :] + log_beta[t + 1, None, :]
        mx = m.max(axis=1)
        log_beta[t] = mx + np.log(np.exp(m - mx[:, None]).sum(axis=1))

    log_gamma = log_alpha + log_beta
    log_gamma -= log_gamma.max(axis=1, keepdims=True)
    gamma = np.exp(log_gamma)
    gamma /= gamma.sum(axis=1, keepdims=True)
    return gamma


def extract_mcmc_diagnostics(idata: az.InferenceData, var_names: list[str] | None = None) -> dict[str, Any]:
    """Extract R-hat, bulk/tail ESS, and divergence count from ArviZ InferenceData (Section A23.1)."""
    summary = az.summary(idata, var_names=var_names)
    r_hat_max = float(summary["r_hat"].max()) if "r_hat" in summary.columns else np.nan
    ess_bulk_min = float(summary["ess_bulk"].min()) if "ess_bulk" in summary.columns else np.nan
    ess_tail_min = float(summary["ess_tail"].min()) if "ess_tail" in summary.columns else np.nan
    divergences = 0
    if hasattr(idata, "sample_stats") and "diverging" in idata.sample_stats:
        divergences = int(idata.sample_stats["diverging"].sum().values)
    return {
        "r_hat_max": r_hat_max,
        "ess_bulk_min": ess_bulk_min,
        "ess_tail_min": ess_tail_min,
        "divergences": divergences,
        "converged": bool(r_hat_max < 1.05 and divergences == 0),
    }


def build_and_sample_bayesian_hmm(
    returns: pd.Series | np.ndarray,
    K: int = 5,
    draws: int = 400,
    tune: int = 400,
    chains: int = 2,
    alpha_diag: float = 8.0,
    alpha_off: float = 1.0,
    target_accept: float = 0.90,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit a marginalized Bayesian Gaussian HMM via PyMC NUTS with ordered means (Section A3.4).

    Marginalizing the discrete state chain via the forward algorithm enables gradient-based NUTS
    sampling with exact log-likelihood, R-hat/ESS diagnostics, and posterior credible intervals
    over smoothed regime probabilities.
    """
    obs_arr = np.asarray(returns, dtype=float)
    alpha_mat = sticky_transition_prior(K=K, alpha=alpha_off, kappa=alpha_diag - alpha_off)

    with pm.Model() as model:
        obs_pt = pm.Data("obs_data", obs_arr)
        P = pm.Dirichlet("P", a=alpha_mat, shape=(K, K))
        pi = pm.Dirichlet("pi", a=np.ones(K), shape=K)
        # Ordered means prevent label switching across MCMC chains
        mu = pm.Normal(
            "mu",
            mu=np.linspace(-0.004, 0.002, K),
            sigma=0.01,
            shape=K,
            transform=pm.distributions.transforms.ordered,
        )
        sigma = pm.HalfNormal("sigma", sigma=0.03, shape=K)

        log_P = pt.log(pt.clip(P, 1e-12, 1.0))
        log_pi = pt.log(pt.clip(pi, 1e-12, 1.0))
        ll = _forward_loglik_pytensor(obs_pt, mu, sigma, log_P, log_pi)
        pm.Potential("hmm_loglik", ll)

        idata = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            cores=1,
            target_accept=target_accept,
            random_seed=seed,
            progressbar=False,
        )

    # Compute posterior distribution of smoothed regime probabilities over posterior draws
    post = idata.posterior
    P_draws = post["P"].values.reshape(-1, K, K)
    pi_draws = post["pi"].values.reshape(-1, K)
    mu_draws = post["mu"].values.reshape(-1, K)
    sig_draws = post["sigma"].values.reshape(-1, K)

    sample_idx = np.linspace(0, len(P_draws) - 1, min(80, len(P_draws)), dtype=int)
    prob_samples = np.stack(
        [
            _forward_backward_probs_np(obs_arr, mu_draws[i], sig_draws[i], P_draws[i], pi_draws[i])
            for i in sample_idx
        ],
        axis=0,
    )  # (S, T, K)

    prob_mean = prob_samples.mean(axis=0)
    prob_lo = np.percentile(prob_samples, 2.5, axis=0)
    prob_hi = np.percentile(prob_samples, 97.5, axis=0)
    diag = extract_mcmc_diagnostics(idata, var_names=["mu", "sigma", "P"])

    return {
        "model": model,
        "idata": idata,
        "prob_mean": prob_mean,
        "prob_ci_lower": prob_lo,
        "prob_ci_upper": prob_hi,
        "diagnostics": diag,
    }
