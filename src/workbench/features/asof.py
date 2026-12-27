"""Point-in-time (as-of) temporal splitting and leakage guards."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from workbench.config import TemporalSplitConfig


@dataclass
class TemporalSplit:
    train_idx: np.ndarray
    valid_idx: np.ndarray
    test_idx: np.ndarray
    cutoff_train_end: pd.Timestamp
    cutoff_valid_end: pd.Timestamp


class TemporalSplitter:
    """Strict chronological splits with expanding-window fold support."""

    def __init__(self, config: TemporalSplitConfig | None = None) -> None:
        self.config = config or TemporalSplitConfig()

    def split(self, frame: pd.DataFrame, time_col: str) -> TemporalSplit:
        if time_col not in frame.columns:
            raise KeyError(f"Missing time column: {time_col}")
        ordered = frame.sort_values(time_col)
        times = pd.to_datetime(ordered[time_col])
        n = len(ordered)
        if n < self.config.min_train_rows:
            raise ValueError(f"Need at least {self.config.min_train_rows} rows, got {n}")

        i_train = int(n * self.config.train_frac)
        i_valid = int(n * (self.config.train_frac + self.config.valid_frac))
        i_train = max(i_train, self.config.min_train_rows)
        i_valid = max(i_valid, i_train + 1)
        i_valid = min(i_valid, n - 1)

        idx = ordered.index.to_numpy()
        train_idx = idx[:i_train]
        valid_idx = idx[i_train:i_valid]
        test_idx = idx[i_valid:]

        return TemporalSplit(
            train_idx=train_idx,
            valid_idx=valid_idx,
            test_idx=test_idx,
            cutoff_train_end=pd.Timestamp(times.iloc[i_train - 1]),
            cutoff_valid_end=pd.Timestamp(times.iloc[i_valid - 1]),
        )

    def expanding_folds(
        self, frame: pd.DataFrame, time_col: str
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Expanding-window temporal CV folds over the train+valid region."""
        split = self.split(frame, time_col)
        ordered = frame.loc[np.concatenate([split.train_idx, split.valid_idx])].sort_values(
            time_col
        )
        idx = ordered.index.to_numpy()
        n = len(idx)
        folds: list[tuple[np.ndarray, np.ndarray]] = []
        n_folds = self.config.n_folds
        # Leave the earliest chunk as pure train seed; fold over the remainder.
        seed = max(self.config.min_train_rows // 2, n // (n_folds + 2))
        fold_size = max(1, (n - seed) // n_folds)
        for k in range(n_folds):
            val_start = seed + k * fold_size
            val_end = n if k == n_folds - 1 else seed + (k + 1) * fold_size
            if val_start >= n:
                break
            train_i = idx[:val_start]
            valid_i = idx[val_start:val_end]
            if len(train_i) == 0 or len(valid_i) == 0:
                continue
            folds.append((train_i, valid_i))
        return folds


def assert_no_future_leakage(
    feature_times: pd.Series,
    asof_times: pd.Series,
    *,
    feature_name: str = "feature",
) -> None:
    """Raise if any feature timestamp is strictly after its row as-of time."""
    ft = pd.to_datetime(feature_times)
    at = pd.to_datetime(asof_times)
    leaked = ft > at
    if leaked.any():
        n = int(leaked.sum())
        raise AssertionError(
            f"Future leakage detected in {feature_name}: {n} rows have feature_time > asof_time"
        )


def point_in_time_filter(
    history: pd.DataFrame,
    entity_col: str,
    time_col: str,
    entity: str,
    asof: pd.Timestamp,
) -> pd.DataFrame:
    """Return history rows for entity with time <= asof (inclusive)."""
    mask = (history[entity_col] == entity) & (pd.to_datetime(history[time_col]) <= asof)
    return history.loc[mask]
