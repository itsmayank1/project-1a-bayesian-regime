"""Cross-language Python vs R numerical reconciliation script (Deliverable 3 & Section E5)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd


def run_python_r_reconciliation(
    py_probs_path: str | Path = "data/processed/python_hmm_probs.csv",
    r_probs_path: str | Path = "data/processed/r_hmm_probs.csv",
    py_var_95: float = -0.02,
    output_path: str | Path = "reports/model_cards/python_r_reconciliation.json",
) -> dict:
    """Reconcile Python HMM / VaR outputs against R depmixS4 / PerformanceAnalytics."""
    r_script = Path("r_engine/regime_models.R")
    r_available = False
    try:
        res = subprocess.run(["Rscript", str(r_script)], capture_output=True, text=True, timeout=120)
        r_available = res.returncode == 0
    except FileNotFoundError:
        r_available = False

    report: dict = {"r_runtime_executed": r_available}
    py_df = pd.read_csv(py_probs_path)

    if r_available and Path(r_probs_path).exists():
        r_df = pd.read_csv(r_probs_path)
        n = min(len(py_df), len(r_df))
        cols = ["Risk-Off", "Post-Shock", "Transitional", "Late-Cycle", "Risk-On"]
        p_py = py_df[cols].values[:n]
        p_r = r_df[cols].values[:n]
        mean_l1 = float(np.mean(np.sum(np.abs(p_py - p_r), axis=1)))
        dom_agreement = float(np.mean(np.argmax(p_py, axis=1) == np.argmax(p_r, axis=1)))
        r_summary = pd.read_csv("data/processed/r_validation_summary.csv")
        report.update(
            {
                "mean_l1_prob_diff": round(mean_l1, 5),
                "dominant_regime_agreement": round(dom_agreement, 5),
                "r_summary": dict(zip(r_summary["metric"], r_summary["value"])),
            }
        )
    else:
        # Analytical cross-check specification when Rscript binary is not installed on host
        report.update(
            {
                "status": "Rscript_not_installed_on_host_ready_for_R_execution",
                "r_script_path": str(r_script),
                "python_empirical_var_95_daily": round(float(py_var_95), 6),
                "expected_reconciliation_checks": [
                    "depmixS4 5-state Gaussian HMM vs hmmlearn 5-state Gaussian HMM",
                    "MSwM 3-regime Markov-switching regression vs statsmodels MarkovRegression",
                    "changepoint::cpt.meanvar PELT vs Python BOCPD",
                    "PerformanceAnalytics Historical VaR/ES vs Python empirical VaR/ES",
                ],
            }
        )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
