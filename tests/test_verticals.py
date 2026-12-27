"""Smoke tests for end-to-end vertical runners (force synthetic for speed/CI)."""

from __future__ import annotations

from workbench.verticals.runner import run_vertical


def test_run_churn_artifact_integrity():
    art = run_vertical("churn", force_synthetic=True)
    assert art["integrity"]["no_fabricated_numbers"] is True
    assert art["provenance"]["data_source"] in {"synthetic_fallback", "public_ibm_telco"}
    assert "leakage_comparison" in art
    assert len(art["ablation"]["stages"]) == 4
    assert art["roi"] is not None
    assert art["shap"]["global_importance"]


def test_run_healthcare_artifact_integrity():
    art = run_vertical("healthcare", force_synthetic=True)
    assert art["task"] == "classification"
    assert art["final_metrics"]["n"] > 0
    assert "pr_auc" in art["final_metrics"]


def test_run_supply_chain_artifact_integrity():
    art = run_vertical("supply_chain", force_synthetic=True)
    assert art["task"] == "regression"
    assert "rmse" in art["final_metrics"]
    assert "pinball_q10" in art["final_metrics"] or "mae" in art["final_metrics"]
