"""Feature-family ablation: Raw -> Temporal -> Interaction/OOF -> Calibration."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import pandas as pd

from workbench.config import ABLATION_STAGES
from workbench.features.asof import TemporalSplitter
from workbench.features.encoding import OutOfFoldBayesianEncoder
from workbench.models.train import train_classifier, train_regressor

Task = Literal["classification", "regression"]
FeatureMatrixFn = Callable[[pd.DataFrame, list[str]], tuple[pd.DataFrame, list[str]]]


def run_ablation(
    frame: pd.DataFrame,
    *,
    target_col: str,
    time_col: str,
    encode_cols: list[str],
    feature_matrix_fn: FeatureMatrixFn,
    task: Task,
) -> dict[str, Any]:
    splitter = TemporalSplitter()
    split = splitter.split(frame, time_col)
    train_df = frame.loc[split.train_idx].copy()
    valid_df = frame.loc[split.valid_idx].copy()
    test_df = frame.loc[split.test_idx].copy()
    train_valid = pd.concat([train_df, valid_df])
    folds = splitter.expanding_folds(train_valid, time_col)

    encoder = OutOfFoldBayesianEncoder()
    train_valid = encoder.fit_transform_oof(
        train_valid, encode_cols, target_col, time_col, folds
    )
    test_enc = encoder.transform(test_df, encode_cols)

    stages_out: list[dict[str, Any]] = []
    prev_primary: float | None = None
    primary_key = "pr_auc" if task == "classification" else "rmse"

    for stage in ABLATION_STAGES:
        groups = [g for g in stage.feature_groups if g != "calibrated"]
        calibrate = "calibrated" in stage.feature_groups and task == "classification"

        X_tv, feats = feature_matrix_fn(train_valid, groups)
        X_te, _ = feature_matrix_fn(test_enc, groups)
        # Align columns
        feats = [f for f in feats if f in X_tv.columns and f in X_te.columns]
        X_tr = X_tv.loc[split.train_idx, feats]
        y_tr = train_valid.loc[split.train_idx, target_col]
        X_va = X_tv.loc[split.valid_idx, feats]
        y_va = train_valid.loc[split.valid_idx, target_col]
        y_te = test_enc[target_col]

        if task == "classification":
            result = train_classifier(
                X_tr,
                y_tr,
                X_te[feats],
                y_te,
                feats,
                X_valid=X_va,
                y_valid=y_va,
                calibrate=calibrate,
            )
        else:
            result = train_regressor(X_tr, y_tr, X_te[feats], y_te, feats)

        metrics = result.metrics
        primary = metrics.get(primary_key)
        lift = None
        if prev_primary is not None and primary is not None:
            if task == "classification":
                lift = float(primary) - float(prev_primary)
            else:
                # Lower is better for RMSE
                lift = float(prev_primary) - float(primary)
        if primary is not None:
            prev_primary = float(primary)

        stages_out.append(
            {
                "stage": stage.name,
                "description": stage.description,
                "feature_groups": stage.feature_groups,
                "n_features": len(feats),
                "features": feats,
                "metrics": metrics,
                "lift_vs_previous_primary": lift,
                "primary_metric": primary_key,
            }
        )

    return {
        "primary_metric": primary_key,
        "stages": stages_out,
        "cutoffs": {
            "train_end": str(split.cutoff_train_end),
            "valid_end": str(split.cutoff_valid_end),
        },
    }
