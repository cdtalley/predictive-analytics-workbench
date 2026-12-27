"""Out-of-fold Bayesian target encoding (leak-free) and naive leaky encoding."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BayesianSmoothing:
    prior_weight: float = 20.0


class OutOfFoldBayesianEncoder:
    """Mean-target encoding with expanding temporal OOF folds (no future labels)."""

    def __init__(self, smoothing: BayesianSmoothing | None = None) -> None:
        self.smoothing = smoothing or BayesianSmoothing()
        self.global_mean_: float = 0.0
        self.mapping_: dict[str, dict[object, float]] = {}

    def _smooth(self, sum_y: float, count: float, prior: float) -> float:
        m = self.smoothing.prior_weight
        return (sum_y + m * prior) / (count + m)

    def fit_transform_oof(
        self,
        frame: pd.DataFrame,
        cols: list[str],
        target_col: str,
        time_col: str,
        folds: list[tuple[np.ndarray, np.ndarray]],
    ) -> pd.DataFrame:
        """Produce OOF encodings for rows covered by folds; fit final map on all train rows."""
        out = frame.copy()
        y = frame[target_col].astype(float)
        self.global_mean_ = float(y.mean()) if len(y) else 0.0

        for col in cols:
            oof = pd.Series(np.nan, index=frame.index, dtype=float)
            for train_idx, valid_idx in folds:
                prior = float(y.loc[train_idx].mean()) if len(train_idx) else self.global_mean_
                stats = (
                    frame.loc[train_idx]
                    .groupby(col, dropna=False)[target_col]
                    .agg(["sum", "count"])
                )
                mapping = {
                    key: self._smooth(float(row["sum"]), float(row["count"]), prior)
                    for key, row in stats.iterrows()
                }
                oof.loc[valid_idx] = (
                    frame.loc[valid_idx, col].map(mapping).fillna(prior).astype(float)
                )
            # Rows never in a valid fold (earliest seed) get prior only (no self-target).
            missing = oof.isna()
            if missing.any():
                oof.loc[missing] = self.global_mean_
            out[f"{col}_te_oof"] = oof

            # Final mapping for transform on held-out future rows.
            prior = self.global_mean_
            stats = frame.groupby(col, dropna=False)[target_col].agg(["sum", "count"])
            self.mapping_[col] = {
                key: self._smooth(float(row["sum"]), float(row["count"]), prior)
                for key, row in stats.iterrows()
            }
        return out

    def transform(self, frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        out = frame.copy()
        for col in cols:
            mapping = self.mapping_.get(col, {})
            out[f"{col}_te_oof"] = (
                frame[col].map(mapping).fillna(self.global_mean_).astype(float)
            )
        return out


def naive_full_history_target_encode(
    frame: pd.DataFrame,
    cols: list[str],
    target_col: str,
) -> pd.DataFrame:
    """Intentionally leaky: encodes using the full sample including future labels.

    Used solely for the Leaky vs Leak-Free comparison study.
    """
    out = frame.copy()
    global_mean = float(frame[target_col].mean())
    for col in cols:
        stats = frame.groupby(col, dropna=False)[target_col].mean()
        out[f"{col}_te_leaky"] = frame[col].map(stats).fillna(global_mean).astype(float)
    return out
