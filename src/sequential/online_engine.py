"""Sequential Monte Carlo (Particle Filter), BOCPD, and Conjugate Posterior Updates (Sections A2, A9, A18.3)."""

from __future__ import annotations

import numpy as np
from scipy import stats


class RegimePersistencePosterior:
    """Beta-Bernoulli conjugate model for regime self-transition probability (Section A2.4)."""

    def __init__(self, alpha: float = 2.0, beta: float = 1.0) -> None:
        self.alpha = float(alpha)
        self.beta = float(beta)

    def update(self, persisted: int, transitioned: int) -> None:
        self.alpha += persisted
        self.beta += transitioned

    def posterior_mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    def credible_interval(self, level: float = 0.95) -> tuple[float, float]:
        lo = (1.0 - level) / 2.0
        hi = 1.0 - lo
        return (
            float(stats.beta.ppf(lo, self.alpha, self.beta)),
            float(stats.beta.ppf(hi, self.alpha, self.beta)),
        )


class DirichletTransitionPosterior:
    """Streaming Dirichlet-Categorical conjugate updater for the K x K transition matrix (Section A2.3 / A9.3)."""

    def __init__(self, alpha_mat: np.ndarray) -> None:
        self.alpha = np.array(alpha_mat, dtype=float)
        self.K = self.alpha.shape[0]

    def update_step(self, prev_state: int, curr_state: int) -> None:
        self.alpha[prev_state, curr_state] += 1.0

    def posterior_mean(self) -> np.ndarray:
        return self.alpha / self.alpha.sum(axis=1, keepdims=True)


class RegimeParticleFilter:
    """Bootstrap Particle Filter for online K-regime HMM posterior tracking (Section A9.1)."""

    def __init__(
        self,
        P: np.ndarray,
        mu: np.ndarray,
        sigma: np.ndarray,
        n_particles: int = 5000,
        seed: int = 42,
    ) -> None:
        self.P = np.asarray(P, dtype=float)
        self.mu = np.asarray(mu, dtype=float)
        self.sigma = np.asarray(sigma, dtype=float)
        self.K = self.P.shape[0]
        self.N = n_particles
        self.rng = np.random.default_rng(seed)
        self.particles = self.rng.integers(0, self.K, size=self.N)
        self.weights = np.full(self.N, 1.0 / self.N)

    def step(self, obs: float) -> np.ndarray:
        """Propagate particles, re-weight by Gaussian emission likelihood, and systematic-resample."""
        # Vectorized transition sampling per state for speed
        cdf = np.cumsum(self.P, axis=1)
        u = self.rng.random(self.N)
        p_cdf = cdf[self.particles]
        self.particles = (u[:, None] < p_cdf).argmax(axis=1)

        like = np.exp(-0.5 * ((obs - self.mu[self.particles]) / self.sigma[self.particles]) ** 2) / (
            self.sigma[self.particles] * np.sqrt(2.0 * np.pi)
        )
        self.weights *= np.maximum(like, 1e-300)
        w_sum = self.weights.sum()
        if w_sum <= 0 or not np.isfinite(w_sum):
            self.weights = np.full(self.N, 1.0 / self.N)
        else:
            self.weights /= w_sum

        ess = 1.0 / np.sum(self.weights**2)
        if ess < self.N / 2.0:
            # Systematic resampling
            positions = (self.rng.random() + np.arange(self.N)) / self.N
            cumsum = np.cumsum(self.weights)
            cumsum[-1] = 1.0
            idx = np.searchsorted(cumsum, positions)
            self.particles = self.particles[idx]
            self.weights = np.full(self.N, 1.0 / self.N)

        post = np.bincount(self.particles, weights=self.weights, minlength=self.K)
        return post / post.sum()

    def run_series(self, obs_series: np.ndarray) -> np.ndarray:
        """Run online particle filter across a full return series -> (T, K) posteriors."""
        return np.vstack([self.step(float(x)) for x in obs_series])


def bocpd(
    data: np.ndarray,
    hazard: float = 1.0 / 100.0,
    mu0: float = 0.0,
    kappa0: float = 1.0,
    alpha0: float = 1.0,
    beta0: float = 1e-4,
    max_run_len: int = 300,
) -> tuple[np.ndarray, np.ndarray]:
    """Bayesian Online Changepoint Detection with Normal-Gamma conjugacy (Adams & MacKay 2007, Section A9.2).

    Returns:
        cp_prob: (T,) probability of a changepoint (run length <= 3) at each step.
        map_run_length: (T,) MAP run length at each step.
    """
    arr = np.asarray(data, dtype=float)
    T = len(arr)
    cp_prob = np.zeros(T, dtype=float)
    map_rl = np.zeros(T, dtype=int)

    R = np.array([1.0], dtype=float)
    mu = np.array([mu0], dtype=float)
    kappa = np.array([kappa0], dtype=float)
    alpha = np.array([alpha0], dtype=float)
    beta = np.array([beta0], dtype=float)

    for t, x in enumerate(arr):
        df = 2.0 * alpha
        scale = np.sqrt(beta * (kappa + 1.0) / (alpha * kappa))
        pred = stats.t.pdf(x, df=df, loc=mu, scale=np.maximum(scale, 1e-6))

        R_growth = R * pred * (1.0 - hazard)
        R_cp = np.sum(R * pred * hazard)
        R_new = np.concatenate([[R_cp], R_growth])
        s = R_new.sum()
        if s > 0 and np.isfinite(s):
            R_new /= s
        else:
            R_new = np.zeros_like(R_new)
            R_new[0] = 1.0

        # Truncate tail for O(T * max_run_len) speed on 18-year daily series
        if len(R_new) > max_run_len:
            R_new = R_new[:max_run_len]
            R_new /= R_new.sum()

        cp_prob[t] = float(R_new[: min(4, len(R_new))].sum())
        map_rl[t] = int(np.argmax(R_new))

        mu_new = (kappa * mu + x) / (kappa + 1.0)
        kappa_new = kappa + 1.0
        alpha_new = alpha + 0.5
        beta_new = beta + (kappa * (x - mu) ** 2) / (2.0 * (kappa + 1.0))

        mu = np.concatenate([[mu0], mu_new])[:max_run_len]
        kappa = np.concatenate([[kappa0], kappa_new])[:max_run_len]
        alpha = np.concatenate([[alpha0], alpha_new])[:max_run_len]
        beta = np.concatenate([[beta0], beta_new])[:max_run_len]
        R = R_new

    return cp_prob, map_rl


def compute_reconciliation_gap(online_probs: np.ndarray, batch_probs: np.ndarray) -> float:
    """Compute mean L1/TV distance between online particle filter and nightly batch posterior (Section A9.3)."""
    tv = 0.5 * np.sum(np.abs(online_probs - batch_probs), axis=-1)
    return float(np.mean(tv))


def retraining_trigger(
    coverage_30d: float,
    target_cov: float,
    psi_max: float,
    recon_gap: float,
    changepoint_active: bool,
) -> tuple[bool, list[str]]:
    """Evaluate drift & health triggers for automated model retraining (Section A18.3)."""
    reasons: list[str] = []
    if coverage_30d < target_cov - 0.05:
        reasons.append("coverage_shortfall")
    if psi_max > 0.25:
        reasons.append("feature_drift")
    if recon_gap > 0.15:
        reasons.append("online_batch_divergence")
    if changepoint_active:
        reasons.append("regime_changepoint")
    return len(reasons) > 0, reasons
