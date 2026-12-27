"""SHAP global and local explanations from fitted tree models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class ShapBundle:
    global_importance: list[dict[str, Any]]
    local_waterfalls: list[dict[str, Any]] = field(default_factory=list)
    backend: str = "shap"
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "global_importance": self.global_importance,
            "local_waterfalls": self.local_waterfalls,
            "backend": self.backend,
            "note": self.note,
        }


def _fallback_importance(model, feature_names: list[str], X) -> ShapBundle:
    """Use model native importances when shap is unavailable."""
    if hasattr(model, "feature_importances_"):
        vals = np.asarray(model.feature_importances_, dtype=float)
    else:
        vals = np.zeros(len(feature_names), dtype=float)
    order = np.argsort(-vals)
    global_imp = [
        {"feature": feature_names[i], "importance": float(vals[i])}
        for i in order
        if i < len(feature_names)
    ]
    return ShapBundle(
        global_importance=global_imp[:25],
        local_waterfalls=[],
        backend="feature_importances_",
        note="SHAP unavailable; fell back to model.feature_importances_",
    )


def compute_shap(
    model,
    X,
    feature_names: list[str],
    *,
    y_true=None,
    entity_ids=None,
    max_samples: int = 200,
    n_local: int = 5,
) -> ShapBundle:
    """Compute global mean-|SHAP| and a few local waterfall drivers."""
    try:
        import shap
    except ImportError:
        return _fallback_importance(model, feature_names, X)

    X_arr = np.asarray(X, dtype=float)
    n = min(len(X_arr), max_samples)
    rng = np.random.default_rng(42)
    idx = rng.choice(len(X_arr), size=n, replace=False) if len(X_arr) > n else np.arange(len(X_arr))
    Xs = X_arr[idx]

    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(Xs)
        if isinstance(shap_values, list):
            # Binary classifier: class-1 SHAP
            sv = np.asarray(shap_values[1] if len(shap_values) > 1 else shap_values[0])
        else:
            sv = np.asarray(shap_values)
        if sv.ndim == 3:
            sv = sv[:, :, -1]
    except Exception:
        return _fallback_importance(model, feature_names, X)

    mean_abs = np.mean(np.abs(sv), axis=0)
    order = np.argsort(-mean_abs)
    global_imp = [
        {"feature": feature_names[i], "importance": float(mean_abs[i])}
        for i in order
        if i < len(feature_names)
    ]

    local: list[dict[str, Any]] = []
    n_local = min(n_local, len(Xs))
    expected = float(getattr(explainer, "expected_value", 0.0))
    if isinstance(getattr(explainer, "expected_value", None), (list, np.ndarray)):
        ev = np.asarray(explainer.expected_value)
        expected = float(ev[-1] if ev.ndim else ev)

    for j in range(n_local):
        row_sv = sv[j]
        top = np.argsort(-np.abs(row_sv))[:10]
        drivers = [
            {
                "feature": feature_names[i],
                "shap_value": float(row_sv[i]),
                "feature_value": float(Xs[j, i]),
            }
            for i in top
            if i < len(feature_names)
        ]
        entity = None
        if entity_ids is not None:
            entity = str(np.asarray(entity_ids)[idx[j]])
        label = None
        if y_true is not None:
            label = float(np.asarray(y_true)[idx[j]])
        local.append(
            {
                "entity_id": entity,
                "label": label,
                "base_value": expected,
                "drivers": drivers,
            }
        )

    return ShapBundle(
        global_importance=global_imp[:25],
        local_waterfalls=local,
        backend="shap.TreeExplainer",
        note=None,
    )
