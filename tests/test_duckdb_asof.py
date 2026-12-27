"""DuckDB as-of aggregates must exclude the current row and future events."""

from __future__ import annotations

import pandas as pd

from workbench.features.duckdb_asof import asof_aggregate


def test_duckdb_asof_excludes_current_and_future():
    df = pd.DataFrame(
        {
            "entity": ["A", "A", "A", "B"],
            "time": pd.to_datetime(
                ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-02"]
            ),
            "y": [1.0, 0.0, 1.0, 1.0],
        }
    )
    got = asof_aggregate(
        df, entity_col="entity", time_col="time", asof_col="time", value_col="y", agg="avg"
    )
    # Row 0: no history -> 0
    assert got.iloc[0] == 0.0
    # Row 1: only first event (1) -> 1
    assert got.iloc[1] == 1.0
    # Row 2: mean of 1,0 -> 0.5
    assert got.iloc[2] == 0.5
    # Row 3 (B): no prior -> 0
    assert got.iloc[3] == 0.0
