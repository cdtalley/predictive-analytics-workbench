"""DuckDB-backed point-in-time joins for entity history aggregations."""

from __future__ import annotations

import duckdb
import pandas as pd


def asof_aggregate(
    events: pd.DataFrame,
    *,
    entity_col: str,
    time_col: str,
    asof_col: str,
    value_col: str,
    agg: str = "mean",
) -> pd.Series:
    """For each row, aggregate `value_col` over the same entity with event_time <= asof.

    Uses DuckDB ASOF-style self join semantics via inequality join. The current row's
    own value is excluded when event times are equal by requiring event_time < asof_time
    OR (event_time = asof_time AND event_rowid < asof_rowid).
    """
    if events.empty:
        return pd.Series(dtype=float)

    frame = events.copy().reset_index(drop=True)
    frame["_rowid"] = frame.index.astype(int)
    frame[time_col] = pd.to_datetime(frame[time_col])
    if asof_col not in frame.columns:
        frame[asof_col] = frame[time_col]
    else:
        frame[asof_col] = pd.to_datetime(frame[asof_col])

    con = duckdb.connect()
    con.register("events", frame)
    sql = f"""
        SELECT
            a._rowid AS rowid,
            COALESCE({agg}(b.{value_col}), 0.0) AS agg_value
        FROM events a
        LEFT JOIN events b
          ON a.{entity_col} = b.{entity_col}
         AND (
              b.{time_col} < a.{asof_col}
              OR (b.{time_col} = a.{asof_col} AND b._rowid < a._rowid)
         )
        GROUP BY a._rowid
        ORDER BY a._rowid
    """
    out = con.execute(sql).fetchdf()
    con.close()
    return pd.Series(out["agg_value"].to_numpy(), index=frame.index, name=f"{value_col}_asof_{agg}")
