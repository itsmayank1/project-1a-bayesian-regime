"""Regime detection models: HMM, Bayesian HMM, RS-VAR, BDL, and Foundation Models."""

from src.models.hmm_models import (
    ORDERED_REGIMES,
    build_and_sample_bayesian_hmm,
    compare_hmm_bic,
    extract_mcmc_diagnostics,
    fit_regime_hmm,
    label_regimes,
    sticky_transition_prior,
    test_geometric_duration,
)

__all__ = [
    "ORDERED_REGIMES",
    "build_and_sample_bayesian_hmm",
    "compare_hmm_bic",
    "extract_mcmc_diagnostics",
    "fit_regime_hmm",
    "label_regimes",
    "sticky_transition_prior",
    "test_geometric_duration",
]
