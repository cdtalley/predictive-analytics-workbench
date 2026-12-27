"""LightGBM / sklearn model training helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import QuantileRegressor

from workbench.config import RANDOM_SEED
from workbench.models.calibrate import CalibratedModel, fit_calibrator
from workbench.models.metrics import classification_metrics, regression_metrics

Task = Literal["classification", "regression"]


@dataclass
class TrainResult:
    task: Task
    model: Any
    metrics: dict[str, Any]
    feature_names: list[str]
    y_true: np.ndarray
    y_pred: np.ndarray
    y_prob: np.ndarray | None = None
    calibrated: CalibratedModel | None = None
    quantile_models: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)


def _lgbm_classifier(**kwargs):
    params = dict(
        n_estimators=120,
        learning_rate=0.05,
        max_depth=5,
        num_leaves=31,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=RANDOM_SEED,
        verbose=-1,
    )
    params.update(kwargs)
    return lgb.LGBMClassifier(**params)


def _lgbm_regressor(**kwargs):
    params = dict(
        n_estimators=120,
        learning_rate=0.05,
        max_depth=5,
        num_leaves=31,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=RANDOM_SEED,
        verbose=-1,
    )
    params.update(kwargs)
    return lgb.LGBMRegressor(**params)


def train_classifier(
    X_train,
    y_train,
    X_test,
    y_test,
    feature_names: list[str],
    *,
    X_valid=None,
    y_valid=None,
    calibrate: bool = False,
    calibrate_method: str = "isotonic",
) -> TrainResult:
    try:
        model = _lgbm_classifier()
        model.fit(X_train, y_train)
    except Exception:
        model = GradientBoostingClassifier(random_state=RANDOM_SEED)
        model.fit(X_train, y_train)

    prob = model.predict_proba(X_test)[:, 1]
    calibrated = None
    if calibrate and X_valid is not None and y_valid is not None:
        calibrated = fit_calibrator(model, X_valid, y_valid, method=calibrate_method)  # type: ignore[arg-type]
        prob = calibrated.predict_proba(X_test)

    metrics = classification_metrics(np.asarray(y_test), prob)
    pred = (prob >= 0.5).astype(int)
    return TrainResult(
        task="classification",
        model=model,
        metrics=metrics,
        feature_names=feature_names,
        y_true=np.asarray(y_test),
        y_pred=pred,
        y_prob=prob,
        calibrated=calibrated,
        extra={"calibrate_method": calibrate_method if calibrate else None},
    )


def train_regressor(
    X_train,
    y_train,
    X_test,
    y_test,
    feature_names: list[str],
    *,
    quantiles: tuple[float, ...] = (0.1, 0.9),
) -> TrainResult:
    try:
        model = _lgbm_regressor()
        model.fit(X_train, y_train)
    except Exception:
        model = GradientBoostingRegressor(random_state=RANDOM_SEED)
        model.fit(X_train, y_train)

    pred = model.predict(X_test)
    q_models: dict[str, Any] = {}
    q_preds: dict[str, np.ndarray] = {}
    for q in quantiles:
        key = f"q{int(q * 100)}"
        try:
            qm = _lgbm_regressor(objective="quantile", alpha=q)
            qm.fit(X_train, y_train)
            q_models[key] = qm
            q_preds[key] = qm.predict(X_test)
        except Exception:
            qm = QuantileRegressor(quantile=q, alpha=0.0, solver="highs")
            qm.fit(X_train, y_train)
            q_models[key] = qm
            q_preds[key] = qm.predict(X_test)

    metrics = regression_metrics(
        np.asarray(y_test),
        pred,
        y_q10=q_preds.get("q10"),
        y_q90=q_preds.get("q90"),
    )
    return TrainResult(
        task="regression",
        model=model,
        metrics=metrics,
        feature_names=feature_names,
        y_true=np.asarray(y_test),
        y_pred=pred,
        quantile_models=q_models,
        extra={"quantile_preds": {k: v.tolist() for k, v in q_preds.items()}},
    )
