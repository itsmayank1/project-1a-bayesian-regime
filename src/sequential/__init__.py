"""Sequential and online regime inference: Particle Filter, BOCPD, and conjugate updates."""

from src.sequential.online_engine import (
    DirichletTransitionPosterior,
    RegimeParticleFilter,
    RegimePersistencePosterior,
    bocpd,
    compute_reconciliation_gap,
    retraining_trigger,
)

__all__ = [
    "DirichletTransitionPosterior",
    "RegimeParticleFilter",
    "RegimePersistencePosterior",
    "bocpd",
    "compute_reconciliation_gap",
    "retraining_trigger",
]
