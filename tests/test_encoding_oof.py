"""OOF Bayesian encoder must not leak a row's own label into its encoding."""

from __future__ import annotations

import numpy as np
import pandas as pd

from workbench.features.asof import TemporalSplitter
from workbench.features.encoding import OutOfFoldBayesianEncoder, naive_full_history_target_encode


def _toy_frame(n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    cat = rng.choice(["a", "b", "c"], size=n)
    # Make category strongly predictive but time-ordered.
    y = (cat == "a").astype(int)
    y = np.where(rng.random(n) < 0.15, 1 - y, y)
    return pd.DataFrame({"date": dates, "cat": cat, "y": y})


def test_oof_encoding_differs_from_leaky_full_history():
    df = _toy_frame()
    splitter = TemporalSplitter()
    split = splitter.split(df, "date")
    train_valid = df.loc[np.concatenate([split.train_idx, split.valid_idx])]
    folds = splitter.expanding_folds(train_valid, "date")

    enc = OutOfFoldBayesianEncoder()
    oof = enc.fit_transform_oof(train_valid, ["cat"], "y", "date", folds)
    leaky = naive_full_history_target_encode(df, ["cat"], "y")

    # On overlapping indices, leaky encodings using full data should generally differ
    # from OOF (which never sees the validation fold labels).
    common = oof.index.intersection(leaky.index)
    # Compare only fold-validation rows (not the seed prior-filled rows).
    fold_valid_idx = np.concatenate([v for _, v in folds])
    fold_valid_idx = [i for i in fold_valid_idx if i in common]
    a = oof.loc[fold_valid_idx, "cat_te_oof"].to_numpy()
    b = leaky.loc[fold_valid_idx, "cat_te_leaky"].to_numpy()
    assert not np.allclose(a, b)


def test_oof_row_does_not_equal_own_label_identity_encoding():
    """With unique categories per row, OOF must not recover the row's own y."""
    n = 300
    df = pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=n, freq="D"),
            "cat": [f"id-{i}" for i in range(n)],
            "y": np.random.default_rng(1).integers(0, 2, size=n),
        }
    )
    splitter = TemporalSplitter()
    folds = splitter.expanding_folds(df, "date")
    enc = OutOfFoldBayesianEncoder()
    out = enc.fit_transform_oof(df, ["cat"], "y", "date", folds)
    # Unique cats never seen in train -> fold prior (not the row's own label).
    fold_valid_idx = np.concatenate([v for _, v in folds])
    encoded = out.loc[fold_valid_idx, "cat_te_oof"].to_numpy()
    labels = out.loc[fold_valid_idx, "y"].to_numpy(dtype=float)
    # Should not be identical to labels (would indicate self-target leakage).
    assert not np.allclose(encoded, labels)
    # Unseen cats map to the train-fold prior in [0, 1], never to the row label.
    assert np.all((encoded >= 0.0) & (encoded <= 1.0))
    assert np.max(np.abs(encoded - labels)) > 0.0
