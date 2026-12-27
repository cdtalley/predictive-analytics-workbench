"""Customer churn & retention feature families."""

from __future__ import annotations

import numpy as np
import pandas as pd

RAW_FEATURES = [
    "tenure_months",
    "recency_days",
    "frequency_30d",
    "monetary_30d",
    "support_tickets_90d",
]
TEMPORAL_FEATURES = [
    "rfm_freq_velocity",
    "rfm_mon_velocity",
    "usage_decay_slope",
    "tenure_norm_hazard",
    "recency_per_tenure",
]
INTERACTION_FEATURES = ["recency_x_tickets", "freq_x_monetary", "plan_basic_flag"]
OOF_FEATURES = ["plan_te_oof", "region_te_oof"]


def build_churn_features(frame: pd.DataFrame) -> pd.DataFrame:
    """RFM velocity, usage-decay, and tenure-normalized hazard features."""
    out = frame.copy()
    out["asof_date"] = pd.to_datetime(out["asof_date"])
    out["signup_date"] = pd.to_datetime(out["signup_date"])
    out["last_active_date"] = pd.to_datetime(out["last_active_date"])

    freq_30 = out["frequency_30d"].astype(float).clip(lower=0)
    freq_90 = out["frequency_90d"].astype(float).clip(lower=freq_30)
    mon_30 = out["monetary_30d"].astype(float).clip(lower=0)
    mon_90 = out["monetary_90d"].astype(float).clip(lower=mon_30)

    # Velocity ratios: recent activity vs longer-window baseline (point-in-time inputs only).
    out["rfm_freq_velocity"] = freq_30 / (freq_90 / 3.0 + 1e-6)
    out["rfm_mon_velocity"] = mon_30 / (mon_90 / 3.0 + 1e-6)

    # Usage-decay slope: (recent - older_third) / window; older approximated from 90d residual.
    older = np.maximum(freq_90 - freq_30, 0.0)
    out["usage_decay_slope"] = (freq_30 - older / 2.0) / 30.0

    tenure = out["tenure_months"].astype(float).clip(lower=1)
    recency = out["recency_days"].astype(float).clip(lower=0)
    # Tenure-normalized hazard proxy: recency pressure scaled by inverse tenure.
    out["tenure_norm_hazard"] = (recency / 30.0) / np.log1p(tenure)
    out["recency_per_tenure"] = recency / tenure

    out["recency_x_tickets"] = recency * out["support_tickets_90d"].astype(float)
    out["freq_x_monetary"] = freq_30 * mon_30
    plan = out["plan"].astype(str).str.lower()
    out["plan_basic_flag"] = plan.str.contains("basic|month").astype(float)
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
