"""Regime-Switching Vector Autoregression (RS-VAR) and Markov-Switching Baseline (Section A8)."""

from __future__ import annotations

from typing import Any

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor
import pytensor.tensor as pt
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

from src.models.hmm_models import extract_mcmc_diagnostics, sticky_transition_prior


def fit_msm_regression(
    returns: pd.Series | np.ndarray,
    k_regimes: int = 3,
    switching_variance: bool = True,
) -> Any:
    """Fit single-feature Markov-switching regression baseline via statsmodels (Section A8.2)."""
    arr = np.asarray(returns, dtype=float)
    mod = MarkovRegression(arr, k_regimes=k_regimes, trend="c", switching_variance=switching_variance)
    return mod.fit(disp=False)


def _rsvar_forward_backward_np(
    Y_curr: np.ndarray,
    Y_prev: np.ndarray,
    c: np.ndarray,
    A_diag: np.ndarray,
    sigma: np.ndarray,
    P: np.ndarray,
    pi: np.ndarray,
) -> np.ndarray:
    """Compute smoothed regime probabilities P(s_t | Y_{1:T}, theta) for diagonal-VAR(1) RS-VAR."""
    T, d = Y_curr.shape
    K = c.shape[0]
    log_P = np.log(np.clip(P, 1e-12, 1.0))
    log_pi = np.log(np.clip(pi, 1e-12, 1.0))

    # mu: (T, K, d)
    mu = c[None, :, :] + Y_prev[:, None, :] * A_diag[None, :, :]
    diff = Y_curr[:, None, :] - mu
    log_emit = -0.5 * np.sum(np.log(2.0 * np.pi * sigma[None, :, :] ** 2) + (diff / sigma[None, :, :]) ** 2, axis=2)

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


def compute_regime_irf(
    A_mats: np.ndarray,
    cov_mats: np.ndarray,
    shock_idx: int = 3,
    response_idx: int = 0,
    horizon: int = 15,
) -> np.ndarray:
    """Compute regime-conditional Cholesky Impulse Response Function (Section A8.4).

    Args:
        A_mats: (K, d, d) VAR(1) transition matrices per regime.
        cov_mats: (K, d, d) innovation covariance matrices per regime.
        shock_idx: Index of shocked variable (e.g. FII_Equity).
        response_idx: Index of responding variable (e.g. NiftyReturn).
    Returns:
        irf: (K, horizon) response path to a 1-s.d. shock in shock_idx.
    """
    K, d, _ = A_mats.shape
    irf = np.zeros((K, horizon))
    for k in range(K):
        chol = np.linalg.cholesky(cov_mats[k] + 1e-6 * np.eye(d))
        shock_vec = chol[:, shock_idx]
        cur = shock_vec.copy()
        irf[k, 0] = cur[response_idx]
        for h in range(1, horizon):
            cur = A_mats[k] @ cur
            irf[k, h] = cur[response_idx]
    return irf


def build_and_sample_bayesian_rsvar(
    Y: pd.DataFrame | np.ndarray,
    K: int = 5,
    draws: int = 300,
    tune: int = 300,
    chains: int = 2,
    alpha_diag: float = 10.0,
    alpha_off: float = 1.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit multivariate Bayesian Regime-Switching VAR(1) via PyMC NUTS (Section A8.3).

    Uses marginalized forward-algorithm log-likelihood over the multivariate feature vector
    (returns, vol, breadth, FII, DII, INR, Gilt) and recovers regime-conditional VAR dynamics,
    empirical regime covariances with credible intervals, and impulse responses.
    """
    Y_arr = np.asarray(Y, dtype=float)
    # Standardize for stable NUTS geometry
    y_mean = Y_arr.mean(axis=0)
    y_std = np.where(Y_arr.std(axis=0) < 1e-8, 1.0, Y_arr.std(axis=0))
    Z = (Y_arr - y_mean) / y_std
    Y_prev = Z[:-1]
    Y_curr = Z[1:]
    T_eff, d = Y_curr.shape

    alpha_mat = sticky_transition_prior(K=K, alpha=alpha_off, kappa=alpha_diag - alpha_off)

    with pm.Model() as model:
        Y_prev_pt = pm.Data("Y_prev", Y_prev)
        Y_curr_pt = pm.Data("Y_curr", Y_curr)

        P = pm.Dirichlet("P", a=alpha_mat, shape=(K, K))
        pi = pm.Dirichlet("pi", a=np.ones(K), shape=K)

        # Ordered intercept on first dimension (Nifty return) prevents label switching
        c0 = pm.Normal(
            "c0",
            mu=np.linspace(-0.8, 0.4, K),
            sigma=0.5,
            shape=K,
            transform=pm.distributions.transforms.ordered,
        )
        c_rest = pm.Normal("c_rest", mu=0.0, sigma=0.5, shape=(K, d - 1))
        c = pm.Deterministic("c", pt.concatenate([c0[:, None], c_rest], axis=1))

        A_diag = pm.Normal("A_diag", mu=0.1, sigma=0.3, shape=(K, d))
        sigma = pm.HalfNormal("sigma", sigma=1.0, shape=(K, d))

        # mu: (T_eff, K, d)
        mu = c[None, :, :] + Y_prev_pt[:, None, :] * A_diag[None, :, :]
        diff = Y_curr_pt[:, None, :] - mu
        log_emit = -0.5 * pt.sum(
            pt.log(2.0 * np.pi * sigma[None, :, :] ** 2) + (diff / sigma[None, :, :]) ** 2,
            axis=2,
        )

        log_P = pt.log(pt.clip(P, 1e-12, 1.0))
        log_pi = pt.log(pt.clip(pi, 1e-12, 1.0))
        alpha_0 = log_pi + log_emit[0]

        def step(log_emit_t, alpha_prev, log_P_mat):
            return pm.math.logsumexp(alpha_prev[:, None] + log_P_mat, axis=0) + log_emit_t

        alphas, _ = pytensor.scan(
            fn=step,
            sequences=[log_emit[1:]],
            outputs_info=[alpha_0],
            non_sequences=[log_P],
        )
        pm.Potential("rsvar_loglik", pm.math.logsumexp(alphas[-1]))

        idata = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            cores=1,
            target_accept=0.90,
            random_seed=seed,
            progressbar=False,
        )

    post = idata.posterior
    P_draws = post["P"].values.reshape(-1, K, K)
    pi_draws = post["pi"].values.reshape(-1, K)
    c_draws = post["c"].values.reshape(-1, K, d)
    A_draws = post["A_diag"].values.reshape(-1, K, d)
    sig_draws = post["sigma"].values.reshape(-1, K, d)

    sample_idx = np.linspace(0, len(P_draws) - 1, min(60, len(P_draws)), dtype=int)
    prob_samples = np.stack(
        [
            _rsvar_forward_backward_np(
                Y_curr, Y_prev, c_draws[i], A_draws[i], sig_draws[i], P_draws[i], pi_draws[i]
            )
            for i in sample_idx
        ],
        axis=0,
    )
    prob_mean = prob_samples.mean(axis=0)
    # Prepend t=0 equal to t=1 posterior so length matches original T
    prob_mean_full = np.vstack([prob_mean[0:1], prob_mean])
    prob_lo_full = np.vstack([np.percentile(prob_samples, 2.5, axis=0)[0:1], np.percentile(prob_samples, 2.5, axis=0)])
    prob_hi_full = np.vstack([np.percentile(prob_samples, 97.5, axis=0)[0:1], np.percentile(prob_samples, 97.5, axis=0)])

    # Estimate regime-conditional VAR(1) matrices & innovation covariances via posterior-weighted OLS
    A_full = np.zeros((K, d, d))
    cov_full = np.zeros((K, d, d))
    for k in range(K):
        w = np.clip(prob_mean[:, k], 1e-4, 1.0)
        w = w / w.sum()
        X_w = Y_prev * np.sqrt(w)[:, None]
        Y_w = Y_curr * np.sqrt(w)[:, None]
        # Ridge-regularized weighted OLS for VAR(1)
        reg = 1e-2 * np.eye(d)
        B_k = np.linalg.solve(X_w.T @ X_w + reg, X_w.T @ Y_w)
        A_full[k] = B_k.T
        resid = Y_curr - Y_prev @ B_k
        cov_full[k] = (resid * w[:, None]).T @ resid + 1e-4 * np.eye(d)

    diag = extract_mcmc_diagnostics(idata, var_names=["c0", "A_diag", "sigma", "P"])
    return {
        "model": model,
        "idata": idata,
        "prob_mean": prob_mean_full,
        "prob_ci_lower": prob_lo_full,
        "prob_ci_upper": prob_hi_full,
        "A_mats": A_full,
        "cov_mats": cov_full,
        "diagnostics": diag,
    }
