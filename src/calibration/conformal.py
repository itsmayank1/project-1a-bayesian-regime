"""Conformal Prediction (Split, APS, Mondrian, Online ACI, CQR) & Calibration Diagnostics (Section A6)."""

from __future__ import annotations

import numpy as np


def split_conformal_classifier(
    cal_probs: np.ndarray,
    y_cal: np.ndarray,
    test_probs: np.ndarray,
    alpha: float = 0.10,
) -> tuple[np.ndarray, float]:
    """Split-conformal prediction sets with marginal coverage >= 1 - alpha (Section A6.2)."""
    cal_scores = 1.0 - cal_probs[np.arange(len(y_cal)), y_cal]
    n = len(cal_scores)
    q_level = min(np.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
    q_hat = float(np.quantile(cal_scores, q_level, method="higher"))
    pred_sets = test_probs >= (1.0 - q_hat)
    # Ensure at least top class is included if threshold is tight
    top_idx = np.argmax(test_probs, axis=1)
    empty_rows = ~pred_sets.any(axis=1)
    pred_sets[empty_rows, top_idx[empty_rows]] = True
    return pred_sets, q_hat


def adaptive_prediction_sets(
    cal_probs: np.ndarray,
    y_cal: np.ndarray,
    test_probs: np.ndarray,
    alpha: float = 0.10,
) -> tuple[np.ndarray, float]:
    """Adaptive Prediction Sets (APS; Romano et al. 2020) for efficient conformal sets (Section A6.3)."""
    sorted_idx = np.argsort(-cal_probs, axis=1)
    sorted_probs = np.take_along_axis(cal_probs, sorted_idx, axis=1)
    cumsum = np.cumsum(sorted_probs, axis=1)
    rank_of_true = np.array([np.where(sorted_idx[i] == y_cal[i])[0][0] for i in range(len(y_cal))])
    cal_scores = cumsum[np.arange(len(y_cal)), rank_of_true]

    n = len(cal_scores)
    q_level = min(np.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
    q_hat = float(np.quantile(cal_scores, q_level, method="higher"))

    sorted_idx_t = np.argsort(-test_probs, axis=1)
    sorted_probs_t = np.take_along_axis(test_probs, sorted_idx_t, axis=1)
    cumsum_t = np.cumsum(sorted_probs_t, axis=1)
    in_set_sorted = cumsum_t <= q_hat
    in_set_sorted[:, 0] = True

    # Map back to original regime column order
    pred_sets = np.zeros_like(in_set_sorted, dtype=bool)
    rows = np.arange(len(test_probs))[:, None]
    pred_sets[rows, sorted_idx_t] = in_set_sorted
    return pred_sets, q_hat


def mondrian_conformal_classifier(
    cal_probs: np.ndarray,
    y_cal: np.ndarray,
    test_probs: np.ndarray,
    K: int = 5,
    alpha: float = 0.10,
) -> tuple[np.ndarray, np.ndarray]:
    """Class-conditional (Mondrian) conformal calibration ensuring coverage within each regime (Section A6.5)."""
    q_hats = np.zeros(K, dtype=float)
    global_scores = 1.0 - cal_probs[np.arange(len(y_cal)), y_cal]
    global_q = float(np.quantile(global_scores, min(np.ceil((len(y_cal) + 1) * (1.0 - alpha)) / len(y_cal), 1.0), method="higher"))

    for k in range(K):
        mask = y_cal == k
        if mask.sum() < 10:
            q_hats[k] = global_q
        else:
            scores_k = 1.0 - cal_probs[mask, k]
            nk = len(scores_k)
            q_lvl = min(np.ceil((nk + 1) * (1.0 - alpha)) / nk, 1.0)
            q_hats[k] = float(np.quantile(scores_k, q_lvl, method="higher"))

    pred_sets = test_probs >= (1.0 - q_hats[None, :])
    top_idx = np.argmax(test_probs, axis=1)
    empty_rows = ~pred_sets.any(axis=1)
    pred_sets[empty_rows, top_idx[empty_rows]] = True
    return pred_sets, q_hats


def adaptive_conformal_inference(
    cal_probs: np.ndarray,
    y_cal: np.ndarray,
    stream_probs: np.ndarray,
    y_stream: np.ndarray,
    alpha_target: float = 0.10,
    gamma: float = 0.01,
) -> dict[str, np.ndarray]:
    """Online Adaptive Conformal Inference (ACI; Gibbs & Candes 2021) under distribution shift (Section A6.5)."""
    cal_scores = 1.0 - cal_probs[np.arange(len(y_cal)), y_cal]
    alpha_t = alpha_target
    T = len(stream_probs)
    pred_sets = np.zeros_like(stream_probs, dtype=bool)
    covered = np.zeros(T, dtype=bool)
    alphas = np.zeros(T, dtype=float)

    for t in range(T):
        q_lvl = min(max(1.0 - alpha_t, 0.0), 1.0)
        q_hat = float(np.quantile(cal_scores, q_lvl, method="higher"))
        pset = stream_probs[t] >= (1.0 - q_hat)
        if not pset.any():
            pset[int(np.argmax(stream_probs[t]))] = True
        cov = bool(pset[y_stream[t]])
        pred_sets[t] = pset
        covered[t] = cov
        alphas[t] = alpha_t

        err_t = 0.0 if cov else 1.0
        alpha_t = float(np.clip(alpha_t + gamma * (alpha_target - err_t), 1e-3, 1.0 - 1e-3))

    return {
        "pred_sets": pred_sets,
        "covered": covered,
        "alpha_path": alphas,
        "mean_coverage": float(covered.mean()),
        "mean_set_size": float(pred_sets.sum(axis=1).mean()),
    }


def cqr_intervals(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_te: np.ndarray,
    alpha: float = 0.10,
) -> tuple[np.ndarray, np.ndarray]:
    """Conformalised Quantile Regression (CQR) for continuous forward-return intervals (Section A6.4)."""
    from sklearn.ensemble import GradientBoostingRegressor

    lo, hi = alpha / 2.0, 1.0 - alpha / 2.0
    q_lo = GradientBoostingRegressor(loss="quantile", alpha=lo, n_estimators=150, random_state=42)
    q_hi = GradientBoostingRegressor(loss="quantile", alpha=hi, n_estimators=150, random_state=42)
    q_lo.fit(X_tr, y_tr)
    q_hi.fit(X_tr, y_tr)

    lo_cal, hi_cal = q_lo.predict(X_cal), q_hi.predict(X_cal)
    E = np.maximum(lo_cal - y_cal, y_cal - hi_cal)
    n = len(E)
    q_lvl = min(np.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
    q = float(np.quantile(E, q_lvl, method="higher"))
    lo_te, hi_te = q_lo.predict(X_te), q_hi.predict(X_te)
    return lo_te - q, hi_te + q


def reliability_diagram(
    probs_max: np.ndarray,
    correct: np.ndarray,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute empirical reliability diagram bins (Section A6.6)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    accuracies, confidences, counts = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        in_bin = (probs_max > lo) & (probs_max <= hi)
        cnt = int(in_bin.sum())
        if cnt > 0:
            accuracies.append(float(correct[in_bin].mean()))
            confidences.append(float(probs_max[in_bin].mean()))
            counts.append(cnt)
        else:
            accuracies.append(0.0)
            confidences.append(float((lo + hi) / 2.0))
            counts.append(0)
    return np.array(accuracies), np.array(confidences), np.array(counts)


def expected_calibration_error(probs_max: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) (Section A6.6)."""
    acc, conf, cnt = reliability_diagram(probs_max, correct, n_bins=n_bins)
    total = max(cnt.sum(), 1)
    return float(np.sum((cnt / total) * np.abs(acc - conf)))
