"""Model Registry, Versioning, and Model Card Generator (Sections A18.2, A18.4 & Deliverable 5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build_model_card(
    model_name: str,
    version: str,
    model_family: str,
    inputs: list[str],
    priors_or_hyperparams: dict[str, Any],
    proper_scores: dict[str, float],
    calibration_metrics: dict[str, float],
    mcmc_diagnostics: dict[str, Any] | None,
    snapshot_hash: str,
    git_commit: str = "HEAD",
) -> dict[str, Any]:
    """Create a structured Model Card entry for SEBI/Model-Risk governance."""
    return {
        "model_name": model_name,
        "version": version,
        "model_family": model_family,
        "inputs": inputs,
        "priors_and_hyperparameters": priors_or_hyperparams,
        "out_of_sample_proper_scores": proper_scores,
        "calibration_metrics": calibration_metrics,
        "mcmc_diagnostics": mcmc_diagnostics or "N/A (non-MCMC)",
        "lineage": {
            "data_snapshot_sha256": snapshot_hash,
            "code_commit": git_commit,
        },
    }


def save_model_registry(cards: list[dict[str, Any]], path: str | Path = "reports/model_cards/model_registry.json") -> Path:
    """Persist immutable model registry & model cards to disk."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"models": cards}, indent=2), encoding="utf-8")
    return out
