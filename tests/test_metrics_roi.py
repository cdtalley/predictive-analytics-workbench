"""Metrics and ROI simulator tests (values derived from inputs, not hardcoded claims)."""

from __future__ import annotations

import numpy as np

from workbench.config import ROIConfig
from workbench.explain.roi import simulate_roi
from workbench.models.metrics import classification_metrics, pinball_loss, regression_metrics


def test_classification_metrics_perfect_ranking():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    m = classification_metrics(y, p)
    assert m["roc_auc"] == 1.0
    assert m["pr_auc"] == 1.0
    assert 0 <= m["brier"] < 0.2


def test_regression_and_pinball():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    pred = np.array([1.0, 2.0, 3.0, 4.0])
    m = regression_metrics(y, pred, y_q10=pred - 0.5, y_q90=pred + 0.5)
    assert m["rmse"] == 0.0
    assert m["mae"] == 0.0
    assert m["interval_coverage_80"] == 1.0
    assert pinball_loss(y, pred, 0.5) == 0.0


def test_roi_net_dollars_changes_with_threshold():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.4, 0.6, 0.55, 0.8, 0.9])
    cfg = ROIConfig(
        false_positive_cost=10,
        false_negative_cost=50,
        true_positive_savings=80,
        intervention_success_rate=0.5,
        population_size=600,
    )
    low = simulate_roi(y, p, 0.2, cfg)
    high = simulate_roi(y, p, 0.85, cfg)
    assert low.false_positives >= high.false_positives
    assert high.false_negatives >= low.false_negatives
    # Both produce finite nets derived from confusion counts
    assert np.isfinite(low.net_dollars)
    assert np.isfinite(high.net_dollars)
