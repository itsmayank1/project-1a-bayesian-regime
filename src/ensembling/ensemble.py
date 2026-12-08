"""Ensembling (BMA + Constrained Stacking), Proper Scoring Rules, and Output Contract (Sections A10 & A14)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import arviz as az
import numpy as np
from scipy.optimize import minimize


def log_loss_score(probs: np.ndarray, y_true: np.ndarray, eps: float = 1e-12) -> float:
    """Strictly proper log-loss scoring rule (Section A14.2)."""
    p = np.clip(probs[np.arange(len(y_true)), y_true], eps, 1.0)
    return float(-np.mean(np.log(p)))


def brier_score(probs: np.ndarray, y_true: np.ndarray, K: int = 5) -> float:
    """Multi-class Brier score bounded in [0, 2] (Section A14.2)."""
    onehot = np.eye(K)[y_true]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def ranked_probability_score(probs: np.ndarray, y_true: np.ndarray, K: int = 5) -> float:
    """Ranked Probability Score (RPS) for ORDERED regimes (Risk-Off -> Risk-On) (Section A14.2)."""
    onehot = np.eye(K)[y_true]
    cdf_pred = np.cumsum(probs, axis=1)
    cdf_obs = np.cumsum(onehot, axis=1)
    return float(np.mean(np.sum((cdf_pred - cdf_obs) ** 2, axis=1)) / max(K - 1, 1))


def brier_decomposition(probs_pos: np.ndarray, y_bin: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    """Murphy (1973) Brier decomposition: Brier = Reliability - Resolution + Uncertainty (Section A14.3)."""
    base = float(np.mean(y_bin))
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    rel, res = 0.0, 0.0
    n = len(y_bin)
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (probs_pos > lo) & (probs_pos <= hi)
        nk = int(m.sum())
        if nk == 0:
            continue
        pk = float(probs_pos[m].mean())
        ok = float(y_bin[m].mean())
        rel += nk * (pk - ok) ** 2
        res += nk * (ok - base) ** 2
    rel /= max(n, 1)
    res /= max(n, 1)
    unc = base * (1.0 - base)
    return {
        "reliability": float(rel),
        "resolution": float(res),
        "uncertainty": float(unc),
        "brier": float(rel - res + unc),
    }


def skill_score(score_model: float, score_reference: float) -> float:
    """Skill score: positive => beats naive reference; 1.0 => perfect (Section A14.4)."""
    return float(1.0 - (score_model / max(score_reference, 1e-12)))


def bma_weights(log_predictive_likelihoods: np.ndarray) -> np.ndarray:
    """Bayesian Model Averaging weights from out-of-sample log-predictive likelihoods (Section A10.1)."""
    ll = np.asarray(log_predictive_likelihoods, dtype=float)
    w = np.exp(ll - ll.max())
    return w / w.sum()


def bma_combine(model_probs: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Combine (M, N, K) or (M, K) model probabilities using simplex weights."""
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    return np.tensordot(w, model_probs, axes=(0, 0))


def fit_stacking_weights(base_probs: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """Constrained time-aware stacking weights minimizing out-of-fold cross-entropy (Section A10.2).

    Args:
        base_probs: (M, N, K) out-of-fold probabilities from M models.
        y_true: (N,) integer regime labels.
    """
    M, N, K = base_probs.shape
    onehot = np.eye(K)[y_true]

    def neg_loglik(w: np.ndarray) -> float:
        w_norm = np.clip(w, 0.0, None)
        s = w_norm.sum()
        w_norm = w_norm / s if s > 0 else np.full(M, 1.0 / M)
        combined = np.tensordot(w_norm, base_probs, axes=(0, 0))
        combined = np.clip(combined, 1e-9, 1.0)
        return float(-np.mean(np.sum(onehot * np.log(combined), axis=1)))

    w0 = np.full(M, 1.0 / M)
    cons = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)
    bnds = [(0.0, 1.0)] * M
    res = minimize(neg_loglik, w0, bounds=bnds, constraints=cons, method="SLSQP")
    w_opt = np.clip(res.x, 0.0, None)
    return w_opt / w_opt.sum()


def compare_bayesian_models_waic(idata_dict: dict[str, az.InferenceData]) -> Any:
    """Compare Bayesian ensemble members via WAIC / PSIS-LOO in ArviZ (Section A10.3)."""
    try:
        return az.compare(idata_dict, ic="waic", scale="deviance")
    except Exception:
        return None


def build_regime_output_contract(
    date_str: str,
    regime_probs: np.ndarray,
    regime_labels: list[str],
    conformal_set_mask: np.ndarray,
    conformal_lower: np.ndarray,
    conformal_upper: np.ndarray,
    model_names: list[str],
    ensemble_weights: np.ndarray,
    epistemic_unc: float,
    aleatoric_unc: float,
    bocpd_changepoint: bool,
    recon_gap: float,
    psi_max: float,
    snapshot_hash: str,
    model_version: str = "ENSEMBLE_v1.0",
) -> dict[str, Any]:
    """Emit the single daily Combined Regime Output Contract (Sections A10.4 & A11.2)."""
    dom_model_idx = int(np.argmax(ensemble_weights))
    dom_regime_idx = int(np.argmax(regime_probs))
    conformal_set = [lbl for lbl, in_s in zip(regime_labels, conformal_set_mask) if in_s]
    conviction = float(1.0 - (len(conformal_set) - 1) / max(len(regime_labels) - 1, 1))

    return {
        "Date": date_str,
        "DateKey": int(date_str.replace("-", "")),
        "DominantRegime": regime_labels[dom_regime_idx],
        "Probabilities": {lbl: round(float(p), 5) for lbl, p in zip(regime_labels, regime_probs)},
        "ConformalSet_90pct": conformal_set,
        "ConformalLower_90pct": round(float(conformal_lower[dom_regime_idx]), 5),
        "ConformalUpper_90pct": round(float(conformal_upper[dom_regime_idx]), 5),
        "Conviction": round(conviction, 5),
        "EpistemicUnc": round(float(epistemic_unc), 5),
        "AleatoricUnc": round(float(aleatoric_unc), 5),
        "DominantModel": model_names[dom_model_idx],
        "DominantModelWeight": round(float(ensemble_weights[dom_model_idx]), 5),
        "HealthFlags": {
            "bocpd_changepoint": bool(bocpd_changepoint),
            "online_batch_recon_gap": round(float(recon_gap), 5),
            "psi_max": round(float(psi_max), 5),
            "healthy": bool((not bocpd_changepoint) and recon_gap <= 0.15 and psi_max <= 0.25),
        },
        "Lineage": {
            "source": model_version,
            "data_snapshot_sha256": snapshot_hash,
            "inference_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        },
    }
