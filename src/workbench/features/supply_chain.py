"""Supply chain / retail demand feature families."""

from __future__ import annotations

import numpy as np
import pandas as pd

from workbench.features.temporal import (
    add_entity_lags,
    add_ewma,
    add_fourier_calendar,
    add_rolling_stats,
)

RAW_FEATURES = ["promo", "lead_time_days", "unit_cost", "price", "dow", "month"]
TEMPORAL_FEATURES = [
    "demand_lag_1",
    "demand_lag_7",
    "demand_lag_14",
    "demand_roll_mean_7",
    "demand_roll_mean_28",
    "demand_roll_std_7",
    "demand_roll_std_28",
    "demand_ewma_7",
    "demand_ewma_28",
    "demand_ewmstd_7",
    "fourier_sin_7",
    "fourier_cos_7",
    "fourier_sin_365",
    "fourier_cos_365",
]
INTERACTION_FEATURES = ["promo_x_lead_time", "promo_x_ewma_7", "price_x_lag_1"]
OOF_FEATURES = ["store_id_te_oof", "category_te_oof"]


def build_supply_chain_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Build demand-forecasting features with shift-based temporal safety."""
    out = frame.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = add_fourier_calendar(out, "date")
    out = add_entity_lags(
        out, entity_col="sku_id", time_col="date", value_col="demand", lags=[1, 7, 14]
    )
    out = add_rolling_stats(
        out, entity_col="sku_id", time_col="date", value_col="demand", windows=[7, 28]
    )
    out = add_ewma(
        out, entity_col="sku_id", time_col="date", value_col="demand", spans=[7, 28]
    )
    out["promo_x_lead_time"] = out["promo"].astype(float) * out["lead_time_days"].astype(float)
    out["promo_x_ewma_7"] = out["promo"].astype(float) * out["demand_ewma_7"].fillna(0.0)
    out["price_x_lag_1"] = out["price"].astype(float) * out["demand_lag_1"].fillna(0.0)
    # Multi-horizon targets (1/7/14 day ahead) for reporting; primary model uses demand.
    out["demand_h1"] = out.groupby("sku_id", sort=False)["demand"].shift(-1)
    out["demand_h7"] = out.groupby("sku_id", sort=False)["demand"].shift(-7)
    out["demand_h14"] = out.groupby("sku_id", sort=False)["demand"].shift(-14)
    return out


def feature_matrix(
    frame: pd.DataFrame,
    groups: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    cols: list[str] = []
    if "raw" in groups:
        cols.extend(RAW_FEATURES)
    if "temporal" in groups:
        cols.extend(TEMPORAL_FEATURES)
    if "interaction" in groups:
        cols.extend(INTERACTION_FEATURES)
    if "oof_encoding" in groups:
        cols.extend([c for c in OOF_FEATURES if c in frame.columns])
    cols = [c for c in cols if c in frame.columns]
    X = frame[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(numeric_only=True)).fillna(0.0)
    return X, cols
