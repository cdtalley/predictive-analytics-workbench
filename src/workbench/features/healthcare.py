"""Healthcare operations / appointment no-show feature families."""

from __future__ import annotations

import numpy as np
import pandas as pd

from workbench.features.duckdb_asof import asof_aggregate
from workbench.features.temporal import add_fourier_calendar, lead_time_spline_bases

RAW_FEATURES = ["age", "sms_reminder", "lead_time_days", "prior_noshows", "prior_kept"]
TEMPORAL_FEATURES = [
    "patient_hist_noshow_rate",
    "patient_hist_appt_count",
    "clinic_dow_utilization",
    "clinic_congestion",
    "fourier_sin_7",
    "fourier_cos_7",
    "lead_time_linear",
    "lead_time_log1p",
    "lead_time_tp_7",
    "lead_time_tp_14",
    "lead_time_tp_30",
]
INTERACTION_FEATURES = ["lead_x_congestion", "noshow_hist_x_lead", "new_patient_flag"]
OOF_FEATURES = ["clinic_id_te_oof", "appointment_type_te_oof"]


def build_healthcare_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Point-in-time patient history, lead-time splines, clinic congestion features."""
    out = frame.copy()
    out["scheduled_date"] = pd.to_datetime(out["scheduled_date"])
    out["booked_date"] = pd.to_datetime(out["booked_date"])
    out = add_fourier_calendar(out, "scheduled_date", periods=[7, 365])

    # Point-in-time patient history via DuckDB as-of aggregate (excludes current row).
    out = out.sort_values(["patient_id", "scheduled_date"]).reset_index(drop=True)
    out["patient_hist_noshow_rate"] = asof_aggregate(
        out,
        entity_col="patient_id",
        time_col="scheduled_date",
        asof_col="scheduled_date",
        value_col="noshow",
        agg="avg",
    )
    out["patient_hist_appt_count"] = asof_aggregate(
        out.assign(_one=1.0),
        entity_col="patient_id",
        time_col="scheduled_date",
        asof_col="scheduled_date",
        value_col="_one",
        agg="sum",
    ).fillna(0.0)

    # Clinic congestion / day-of-week utilization (provided as of scheduled day).
    out["clinic_congestion"] = out["clinic_day_utilization"].astype(float)
    out["clinic_dow_utilization"] = (
        out.groupby(["clinic_id", out["scheduled_date"].dt.day_of_week], sort=False)[
            "clinic_day_utilization"
        ].transform("mean")
    )

    spline = lead_time_spline_bases(out["lead_time_days"])
    out = pd.concat([out, spline], axis=1)

    out["lead_x_congestion"] = out["lead_time_days"].astype(float) * out["clinic_congestion"]
    out["noshow_hist_x_lead"] = out["patient_hist_noshow_rate"] * out["lead_time_days"].astype(
        float
    )
    out["new_patient_flag"] = (out["patient_hist_appt_count"] == 0).astype(float)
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
