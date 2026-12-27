"""Evaluation metrics computed from real predictions (never hardcoded)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)


def _safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, y_score))


def _safe_ap(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    return float(average_precision_score(y_true, y_score))


def classification_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    return {
        "roc_auc": _safe_auc(y_true, y_prob),
        "pr_auc": _safe_ap(y_true, y_prob),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "n": int(len(y_true)),
        "positive_rate": float(y_true.mean()) if len(y_true) else None,
    }


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_true - y_pred
    return float(np.mean(np.maximum(quantile * err, (quantile - 1) * err)))


def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    y_q10: np.ndarray | None = None,
    y_q90: np.ndarray | None = None,
) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    out: dict[str, Any] = {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "n": int(len(y_true)),
    }
    if y_q10 is not None and y_q90 is not None:
        out["pinball_q10"] = pinball_loss(y_true, y_q10, 0.1)
        out["pinball_q90"] = pinball_loss(y_true, y_q90, 0.9)
        inside = (y_true >= np.asarray(y_q10)) & (y_true <= np.asarray(y_q90))
        out["interval_coverage_80"] = float(inside.mean())
    return out
