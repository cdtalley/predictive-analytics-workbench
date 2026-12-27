"""Leakage regression tests: no future information in point-in-time features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from workbench.data.generators import generate_healthcare, generate_supply_chain
from workbench.features.asof import (
    TemporalSplitter,
    assert_no_future_leakage,
    point_in_time_filter,
)
from workbench.features.healthcare import build_healthcare_features
from workbench.features.supply_chain import build_supply_chain_features


def test_temporal_split_is_chronological():
    dates = pd.date_range("2022-01-01", periods=500, freq="D")
    df = pd.DataFrame({"date": dates, "y": np.arange(500)})
    split = TemporalSplitter().split(df, "date")
    train_max = df.loc[split.train_idx, "date"].max()
    valid_min = df.loc[split.valid_idx, "date"].min()
    valid_max = df.loc[split.valid_idx, "date"].max()
    test_min = df.loc[split.test_idx, "date"].min()
    assert train_max <= valid_min
    assert valid_max <= test_min


def test_assert_no_future_leakage_raises():
    feature_times = pd.Series(pd.to_datetime(["2024-01-02", "2024-01-01"]))
    asof = pd.Series(pd.to_datetime(["2024-01-01", "2024-01-01"]))
    with pytest.raises(AssertionError, match="Future leakage"):
        assert_no_future_leakage(feature_times, asof, feature_name="demo")


def test_assert_no_future_leakage_passes_on_asof_safe():
    feature_times = pd.Series(pd.to_datetime(["2024-01-01", "2023-12-31"]))
    asof = pd.Series(pd.to_datetime(["2024-01-01", "2024-01-01"]))
    assert_no_future_leakage(feature_times, asof)


def test_point_in_time_filter_excludes_future_rows():
    hist = pd.DataFrame(
        {
            "entity": ["A", "A", "A"],
            "time": pd.to_datetime(["2024-01-01", "2024-01-05", "2024-01-10"]),
            "v": [1, 2, 3],
        }
    )
    out = point_in_time_filter(hist, "entity", "time", "A", pd.Timestamp("2024-01-05"))
    assert list(out["v"]) == [1, 2]


def test_supply_chain_lags_do_not_use_same_day_demand():
    df = generate_supply_chain(n_skus=3, n_days=60, seed=0)
    feat = build_supply_chain_features(df)
    # lag_1 must equal previous day's demand for the same SKU
    sample = feat.sort_values(["sku_id", "date"])
    for _sku, g in sample.groupby("sku_id"):
        g = g.reset_index(drop=True)
        for i in range(1, len(g)):
            expected = g.loc[i - 1, "demand"]
            got = g.loc[i, "demand_lag_1"]
            if pd.notna(got):
                assert got == pytest.approx(expected)


def test_healthcare_history_excludes_current_label():
    df = generate_healthcare(n_appointments=300, seed=1)
    feat = build_healthcare_features(df)
    # First appointment per patient must have hist count 0 and rate 0
    first = feat.sort_values(["patient_id", "scheduled_date"]).groupby("patient_id").head(1)
    assert (first["patient_hist_appt_count"] == 0).all()
    assert (first["patient_hist_noshow_rate"] == 0).all()

    # Expanding mean of prior noshows must not include current row
    for _pid, g in feat.groupby("patient_id"):
        g = g.sort_values("scheduled_date").reset_index(drop=True)
        for i in range(len(g)):
            prior = g.loc[: i - 1, "noshow"] if i > 0 else pd.Series(dtype=float)
            if len(prior) == 0:
                assert g.loc[i, "patient_hist_noshow_rate"] == 0.0
            else:
                assert g.loc[i, "patient_hist_noshow_rate"] == pytest.approx(float(prior.mean()))
