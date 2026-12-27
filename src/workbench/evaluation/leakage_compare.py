"""Leaky vs leak-free validation comparison.

Measures how a naive random split + full-history target encoding inflates
offline metrics relative to strict temporal point-in-time validation.
"""

from __future__ import annotations

from typing import Any, Literal

import pandas as pd
from sklearn.model_selection import train_test_split

from workbench.config import RANDOM_SEED
from workbench.features.asof import TemporalSplitter
from workbench.features.encoding import OutOfFoldBayesianEncoder, naive_full_history_target_encode
from workbench.models.train import train_classifier, train_regressor

Task = Literal["classification", "regression"]


def run_leakage_comparison(
    frame: pd.DataFrame,
    *,
    target_col: str,
    time_col: str,
    encode_cols: list[str],
    feature_cols: list[str],
    task: Task,
) -> dict[str, Any]:
    """Return side-by-side metrics for leaky vs leak-free protocols."""
    splitter = TemporalSplitter()
    split = splitter.split(frame, time_col)

    # ----- Leak-free: temporal split + OOF encodings fit on train only -----
    train_df = frame.loc[split.train_idx].copy()
    valid_df = frame.loc[split.valid_idx].copy()
    test_df = frame.loc[split.test_idx].copy()
    folds = splitter.expanding_folds(pd.concat([train_df, valid_df]), time_col)

    encoder = OutOfFoldBayesianEncoder()
    train_valid = pd.concat([train_df, valid_df])
    train_valid = encoder.fit_transform_oof(
        train_valid, encode_cols, target_col, time_col, folds
    )
    test_enc = encoder.transform(test_df, encode_cols)

    oof_cols = [f"{c}_te_oof" for c in encode_cols]
    feats = [c for c in feature_cols if c in train_valid.columns] + [
        c for c in oof_cols if c in train_valid.columns
    ]

    X_tr = train_valid.loc[split.train_idx, feats].fillna(0.0)
    y_tr = train_valid.loc[split.train_idx, target_col]
    X_te = test_enc[feats].fillna(0.0)
    y_te = test_enc[target_col]
    X_va = train_valid.loc[split.valid_idx, feats].fillna(0.0)
    y_va = train_valid.loc[split.valid_idx, target_col]

    if task == "classification":
        leak_free = train_classifier(X_tr, y_tr, X_te, y_te, feats, X_valid=X_va, y_valid=y_va)
        lf_metrics = leak_free.metrics
    else:
        leak_free = train_regressor(X_tr, y_tr, X_te, y_te, feats)
        lf_metrics = leak_free.metrics

    # ----- Leaky: random split + full-history target encoding on ALL rows -----
    leaky_frame = naive_full_history_target_encode(frame, encode_cols, target_col)
    leaky_cols = [f"{c}_te_leaky" for c in encode_cols]
    lfeats = [c for c in feature_cols if c in leaky_frame.columns] + leaky_cols
    X_all = leaky_frame[lfeats].fillna(0.0)
    y_all = leaky_frame[target_col]
    X_tr_l, X_te_l, y_tr_l, y_te_l = train_test_split(
        X_all, y_all, test_size=0.2, random_state=RANDOM_SEED, shuffle=True
    )
    if task == "classification":
        leaky = train_classifier(X_tr_l, y_tr_l, X_te_l, y_te_l, lfeats)
        lk_metrics = leaky.metrics
    else:
        leaky = train_regressor(X_tr_l, y_tr_l, X_te_l, y_te_l, lfeats)
        lk_metrics = leaky.metrics

    inflation: dict[str, Any] = {}
    for key in set(lf_metrics) & set(lk_metrics):
        a, b = lf_metrics[key], lk_metrics[key]
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a is not None and b is not None:
            inflation[key] = {
                "leak_free": a,
                "leaky": b,
                "abs_delta_leaky_minus_leakfree": float(b) - float(a),
            }

    return {
        "protocol": {
            "leak_free": "temporal_split + OOF_bayesian_target_encoding",
            "leaky": "random_split + full_history_target_encoding",
        },
        "leak_free_metrics": lf_metrics,
        "leaky_metrics": lk_metrics,
        "inflation": inflation,
        "cutoffs": {
            "train_end": str(split.cutoff_train_end),
            "valid_end": str(split.cutoff_valid_end),
        },
        "n_train": int(len(split.train_idx)),
        "n_valid": int(len(split.valid_idx)),
        "n_test": int(len(split.test_idx)),
    }
