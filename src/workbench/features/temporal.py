"""Lag, rolling, EWMA, and Fourier calendar feature helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_fourier_calendar(frame: pd.DataFrame, time_col: str, periods: list[int] | None = None) -> pd.DataFrame:
    """Cyclical Fourier encodings for day-of-year / week seasonality."""
    periods = periods or [7, 365]
    out = frame.copy()
    ts = pd.to_datetime(out[time_col])
    doy = ts.dt.day_of_year.astype(float)
    dow = ts.dt.day_of_week.astype(float)
    out["dow"] = dow
    out["month"] = ts.dt.month.astype(float)
    for p in periods:
        base = doy if p >= 30 else dow
        out[f"fourier_sin_{p}"] = np.sin(2 * np.pi * base / p)
        out[f"fourier_cos_{p}"] = np.cos(2 * np.pi * base / p)
    return out


def add_entity_lags(
    frame: pd.DataFrame,
    *,
    entity_col: str,
    time_col: str,
    value_col: str,
    lags: list[int],
) -> pd.DataFrame:
    """Point-in-time safe lags: shift within entity after chronological sort."""
    out = frame.sort_values([entity_col, time_col]).copy()
    for lag in lags:
        out[f"{value_col}_lag_{lag}"] = out.groupby(entity_col, sort=False)[value_col].shift(lag)
    return out


def add_rolling_stats(
    frame: pd.DataFrame,
    *,
    entity_col: str,
    time_col: str,
    value_col: str,
    windows: list[int],
) -> pd.DataFrame:
    """Expanding-safe rolling mean/std using only past values (shift 1)."""
    out = frame.sort_values([entity_col, time_col]).copy()
    g = out.groupby(entity_col, sort=False)[value_col]
    for w in windows:
        rolled = g.transform(lambda s, ww=w: s.shift(1).rolling(ww, min_periods=1).mean())
        vol = g.transform(lambda s, ww=w: s.shift(1).rolling(ww, min_periods=1).std())
        out[f"{value_col}_roll_mean_{w}"] = rolled
        out[f"{value_col}_roll_std_{w}"] = vol.fillna(0.0)
    return out


def add_ewma(
    frame: pd.DataFrame,
    *,
    entity_col: str,
    time_col: str,
    value_col: str,
    spans: list[int],
) -> pd.DataFrame:
    """EWMA / volatility using shifted series (no same-day leakage)."""
    out = frame.sort_values([entity_col, time_col]).copy()
    g = out.groupby(entity_col, sort=False)[value_col]
    for span in spans:
        ewma = g.transform(lambda s, sp=span: s.shift(1).ewm(span=sp, adjust=False).mean())
        ewmstd = g.transform(lambda s, sp=span: s.shift(1).ewm(span=sp, adjust=False).std())
        out[f"{value_col}_ewma_{span}"] = ewma
        out[f"{value_col}_ewmstd_{span}"] = ewmstd.fillna(0.0)
    return out


def lead_time_spline_bases(lead_time: pd.Series, knots: list[float] | None = None) -> pd.DataFrame:
    """Simple truncated-power spline bases for appointment / order lead time."""
    knots = knots or [1.0, 7.0, 14.0, 30.0]
    x = lead_time.astype(float).clip(lower=0)
    cols = {"lead_time_linear": x, "lead_time_log1p": np.log1p(x)}
    for k in knots:
        cols[f"lead_time_tp_{int(k)}"] = np.maximum(0.0, x - k) ** 2
    return pd.DataFrame(cols, index=lead_time.index)
