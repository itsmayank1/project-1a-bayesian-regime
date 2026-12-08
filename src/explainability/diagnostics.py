"""Explainability (SHAP, Permutation Importance on RPS) and PSI Drift Monitoring (Section A17)."""

from __future__ import annotations

from typing import Any

import numpy as np
import shap

from src.ensembling.ensemble import ranked_probability_score


def explain_regime_call_shap(
    predict_fn: Any,
    X_background: np.ndarray,
    x_today: np.ndarray,
    feature_names: list[str],
    dominant_regime_idx: int,
    nsamples: int = 100,
) -> dict[str, Any]:
    """KernelSHAP attribution for a single day's dominant regime call (Section A17.1)."""
    bg = X_background[: min(50, len(X_background))]
    explainer = shap.KernelExplainer(predict_fn, bg)
    x_2d = x_today.reshape(1, -1)
    shap_vals = explainer.shap_values(x_2d, nsamples=nsamples, silent=True)

    # Handle both list-of-arrays (old shap) and 3D array (new shap)
    if isinstance(shap_vals, list):
        sv_regime = np.asarray(shap_vals[dominant_regime_idx]).ravel()
    else:
        arr = np.asarray(shap_vals)
        if arr.ndim == 3:
            sv_regime = arr[0, :, dominant_regime_idx]
        else:
            sv_regime = arr.ravel()

    contribs = dict(zip(feature_names, [float(v) for v in sv_regime]))
    sorted_pos = sorted(contribs.items(), key=lambda kv: kv[1], reverse=True)[:5]
    sorted_neg = sorted(contribs.items(), key=lambda kv: kv[1])[:5]
    return {
        "top_positive": sorted_pos,
        "top_negative": sorted_neg,
        "all_contributions": contribs,
    }


def permutation_importance_rps(
    predict_fn: Any,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    K: int = 5,
    n_repeats: int = 5,
    seed: int = 42,
) -> dict[str, float]:
    """Global permutation importance measured by RPS degradation (Section A17.2)."""
    rng = np.random.default_rng(seed)
    base = ranked_probability_score(predict_fn(X), y, K=K)
    importances: dict[str, float] = {}
    for j, name in enumerate(feature_names):
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            drops.append(ranked_probability_score(predict_fn(Xp), y, K=K) - base)
        importances[name] = float(np.mean(drops))
    return dict(sorted(importances.items(), key=lambda kv: kv[1], reverse=True))


def population_stability_index(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """Population Stability Index (PSI > 0.25 signals significant distribution shift) (Section A17.4)."""
    qs = np.quantile(expected, np.linspace(0.0, 1.0, n_bins + 1))
    qs[0], qs[-1] = -np.inf, np.inf
    e = np.histogram(expected, qs)[0] / max(len(expected), 1)
    a = np.histogram(actual, qs)[0] / max(len(actual), 1)
    e = np.clip(e, 1e-6, None)
    a = np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))
