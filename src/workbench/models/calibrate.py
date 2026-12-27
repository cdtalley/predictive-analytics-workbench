"""Probability calibration (isotonic / Platt)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

Method = Literal["isotonic", "sigmoid"]


@dataclass
class CalibratedModel:
    method: Method
    calibrator: Any

    def predict_proba(self, X) -> np.ndarray:
        proba = self.calibrator.predict_proba(X)
        return proba[:, 1]


def fit_calibrator(
    base_estimator,
    X_valid,
    y_valid,
    method: Method = "isotonic",
) -> CalibratedModel:
    """Calibrate a fitted classifier using a held-out temporal validation set."""
    # sklearn>=1.6 FrozenEstimator; fall back to cv='prefit' pattern via CalibratedClassifierCV
    try:
        calibrator = CalibratedClassifierCV(FrozenEstimator(base_estimator), method=method)
    except Exception:
        calibrator = CalibratedClassifierCV(base_estimator, method=method, cv="prefit")
    calibrator.fit(X_valid, y_valid)
    return CalibratedModel(method=method, calibrator=calibrator)
